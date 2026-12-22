"""
Data Science va Information Retrieval (IR) Filtrlari uchun Unit + Quantitative Evaluation Testlar.

Tekshiriladigan qatlamlar:
  1. `ir_reranker.py`: transliteratsiya, fonetik fuzzy moslik, BM25+, Term Proximity, RRF, MMR, boilerplate, IR metrikalari.
  2. `offline_rag_db.py` & `rag_engine.py`: kirill so'rovlar, RRF/BM25+/Proximity, MMR diversifikatsiya va Zero-Poisoning himoyasi.
  3. `search_orchestrator.py` & `session_web_cache.py`: boilerplate rad etish, ko'p provayder konsensus bonusi,
     turli URL dagi yaqin-dublikatlarni birlashtirish, parafraz gaplarni 500 token ichida kesish.
  4. Quantitative IR Benchmark: MRR >= 0.90 va nDCG@3 >= 0.85.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import ir_reranker as ir
import offline_rag_db as orag
from rag_engine import HybridUzbekRAGEngine
import search_orchestrator as so
import session_web_cache as swc


class TestIRRerankerCore(unittest.TestCase):
    def test_transliterate_cyrillic_and_diacritics(self):
        self.assertEqual(ir.transliterate_to_latin("Амир Темур"), "amir temur")
        self.assertEqual(ir.transliterate_to_latin("Ал-Хоразмий"), "al-xorazmiy")
        self.assertIn("o'zbekiston", ir.transliterate_to_latin("Ўзбекистон"))

    def test_cross_script_phonetic_fuzzy_match_precision(self):
        self.assertTrue(ir.fuzzy_token_match("Timur", {"temur", "samarqand"}))
        self.assertTrue(ir.fuzzy_token_match("Bukhara", {"buxoro", "tarixi"}))
        self.assertTrue(ir.fuzzy_token_match("Khwarizmi", {"xorazmiy", "algebra"}))
        self.assertTrue(ir.fuzzy_token_match("Samarkand", {"samarqand", "poytaxt"}))
        self.assertTrue(ir.fuzzy_token_match("Темур", {"temur", "amir"}))
        # False-positive himoyasi
        self.assertFalse(ir.fuzzy_token_match("Qutbiddin", {"xorazmiy", "muhammad"}))
        self.assertFalse(ir.fuzzy_token_match("Texas", {"temur", "toshkent"}))
        self.assertFalse(ir.fuzzy_token_match("Sulaymon", {"temur", "bobur"}))

    def test_bm25_plus_prefers_rare_entity_over_common_words(self):
        q_toks = ir.tokenize_ir("Anqara jangi 1402 Amir Temur")
        docs = [
            ir.tokenize_ir("Amir Temur tarixda buyuk sarkarda bo'lgan va ko'p yurishlar qilgan."),
            ir.tokenize_ir("1402 yilda Anqara jangi Amir Temur va Boyazid I o'rtasida bo'lib o'tdi."),
            ir.tokenize_ir("Samarqand shahri tarixiy obidalar va madrasalarga boy."),
        ]
        scores = ir.bm25_plus_scores(q_toks, docs)
        self.assertGreater(scores[1], scores[0])
        self.assertGreater(scores[1], scores[2])

    def test_term_proximity_prefers_tight_phrase_over_scattered(self):
        q_toks = ir.tokenize_ir("event loop javascript")
        tight = ir.tokenize_ir("JavaScript event loop call stack va microtask navbatini boshqaradi.")
        scattered = ir.tokenize_ir(
            "JavaScript tilida ko'plab kutubxonalar mavjud bo'lib foydalanuvchilar "
            "event handler yozadilar keyin esa dasturda katta for loop ishlatiladi."
        )
        self.assertGreater(
            ir.compute_proximity_score(q_toks, tight),
            ir.compute_proximity_score(q_toks, scattered),
        )

    def test_rrf_consensus_boosts_agreed_document(self):
        r1 = ["docA", "docB", "docC"]
        r2 = ["docB", "docA", "docD"]
        r3 = ["docB", "docC", "docA"]
        fused = ir.reciprocal_rank_fusion([(r1, 1.0), (r2, 1.0), (r3, 1.0)], k=60)
        self.assertGreater(fused["docB"], fused["docC"])
        self.assertGreater(fused["docB"], fused["docD"])

    def test_mmr_suppresses_near_duplicate_and_selects_diverse(self):
        items = [
            {"id": "1", "score": 0.95, "text": "Amir Temur 1336 yilda Kesh yaqinidagi Xo'ja Ilg'or qishlog'ida tug'ilgan."},
            {"id": "2", "score": 0.93, "text": "Amir Temur 1336 yilda Kesh yaqinidagi Xo'ja Ilg'or qishlog'ida tavallud topgan."},
            {"id": "3", "score": 0.85, "text": "Amir Temur 1402 yilda Anqara jangida Usmonli sultoni Boyazid I ni mag'lub etgan."},
        ]
        selected = ir.mmr_select(
            items,
            top_k=2,
            score_fn=lambda x: x["score"],
            text_fn=lambda x: x["text"],
            lambda_param=0.75,
            hard_dedup_sim=0.78,
        )
        sel_ids = [s["id"] for s in selected]
        self.assertEqual(sel_ids, ["1", "3"])

    def test_boilerplate_detector_flags_seo_junk(self):
        junk = "Accept all cookies | Privacy Policy | Terms of Service | Subscribe to our newsletter. All rights reserved."
        factual = "Muhammad al-Xorazmiy (780-850) Bag'doddagi Bayt ul-Hikmada algebra asoslarini yaratgan."
        q_junk = ir.score_snippet_information_quality(junk)
        q_fact = ir.score_snippet_information_quality(factual)
        self.assertTrue(q_junk["is_boilerplate"])
        self.assertFalse(q_fact["is_boilerplate"])
        self.assertGreater(q_fact["quality_score"], q_junk["quality_score"] + 0.35)

    def test_evaluate_ir_metrics_math(self):
        m_perfect = ir.evaluate_ir_metrics(["a", "b", "c"], {"a", "b"}, k=3)
        self.assertEqual(m_perfect["mrr"], 1.0)
        self.assertEqual(m_perfect["ndcg_at_k"], 1.0)
        self.assertEqual(m_perfect["recall_at_k"], 1.0)
        m_second = ir.evaluate_ir_metrics(["x", "a", "y"], {"a"}, k=3)
        self.assertEqual(m_second["mrr"], 0.5)
        self.assertGreater(m_perfect["ndcg_at_k"], m_second["ndcg_at_k"])


class TestOfflineRAGAndTechRAGUpgrades(unittest.TestCase):
    def test_offline_rag_cyrillic_queries_and_zero_poisoning(self):
        orag.init_offline_rag_db()
        res_temur = orag.search_offline_rag("Амир Темур ким?", top_k=2)
        self.assertTrue(res_temur, "Kirillcha 'Амир Темур ким?' so'rovi oflayn bazadan topilishi kerak")
        self.assertIn("temur", res_temur[0]["title"].lower())
        self.assertIn("rrf_score", res_temur[0])
        self.assertIn("bm25_plus", res_temur[0])
        self.assertIn("proximity_score", res_temur[0])

        res_xorazmiy = orag.search_offline_rag("Ал-Хоразмий ҳақида маълумот", top_k=2)
        self.assertTrue(res_xorazmiy)
        self.assertIn("xorazmiy", res_xorazmiy[0]["title"].lower())

        # Zero-Poisoning gate kirill va lotin yozuvda ham 100% ishlashi shart
        self.assertEqual(orag.search_offline_rag("Мирзо Қутбиддин ал-Хоразмий ким?", top_k=2), [])
        self.assertEqual(orag.search_offline_rag("Mirzo Qutbiddin al-Xorazmiy haqida", top_k=2), [])
        self.assertEqual(orag.search_offline_rag("Sulton Sulaymon kim?", top_k=2), [])

    def test_hybrid_rag_engine_cyrillic_and_mmr_dedup(self):
        kb_text = (
            "=== [ID: KB-01] | [KATEGORIYA: Tarix] | [MAVZU: Amir Temur biografiyasi] ===\n"
            "Amir Temur 1336 yilda Kesh yaqinidagi Xo'ja Ilg'or qishlog'ida tug'ilgan va Samarqandni poytaxt qilgan.\n\n"
            "=== [ID: KB-02] | [KATEGORIYA: Tarix] | [MAVZU: Amir Temur tarjimai holi] ===\n"
            "Amir Temur 1336 yilda Kesh yaqinidagi Xo'ja Ilg'or qishlog'ida tug'ilgan va Samarqandni poytaxt qilgan.\n\n"
            "=== [ID: KB-03] | [KATEGORIYA: Tarix] | [MAVZU: Amir Temur Anqara jangi] ===\n"
            "1402 yilda Amir Temur Anqara jangida Usmonli imperiyasi sultoni Boyazid I ustidan g'alaba qozongan.\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
            tmp.write(kb_text)
            tmp_path = tmp.name
        try:
            engine = HybridUzbekRAGEngine(kb_path=tmp_path)
            res = engine.retrieve("Амир Темур Самарқанд ва Анқара жанги", top_k=2, relevance_threshold=0.15)
            accepted = res["accepted_chunks"]
            self.assertEqual(len(accepted), 2)
            ids = {c["id"] for c in accepted}
            # KB-01 va KB-02 deyarli bir xil dublikat bo'lgani uchun MMR ikkinchisini tashlab KB-03 ni oladi
            self.assertIn("KB-03", ids)
            self.assertEqual(len(ids & {"KB-01", "KB-02"}), 1)
            self.assertIn("bm25_score", accepted[0])
            self.assertIn("proximity_score", accepted[0])
            self.assertIn("rrf_score", accepted[0])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_tech_rag_rrf_and_budget(self):
        orag.init_offline_rag_db()
        hits = orag.search_tech_docs_fts("FastAPI async dependency injection", categories=["backend"], top_k=2, max_chars=1400)
        self.assertTrue(hits)
        total_len = sum(len(h["content"]) for h in hits)
        self.assertLessEqual(total_len, 1400)
        self.assertGreater(hits[0]["rrf_score"], 0.0)
        self.assertIn("bm25_plus", hits[0])
        self.assertIn("proximity_score", hits[0])


class TestWebSearchAndSessionCacheIR(unittest.TestCase):
    def test_boilerplate_rejected_and_transliteration_matched(self):
        hits = [
            so.SearchHit(
                title="Privacy Policy & Cookies",
                snippet="Accept all cookies. Terms of service. Subscribe to our newsletter. All rights reserved. Temur.",
                url="https://spam-blog.example/temur-cookie",
                source="spam-blog.example",
                provider="live_web",
                trust_tier="web",
            ),
            so.SearchHit(
                title="Timur - Conqueror of Samarkand",
                snippet="Timur (1336-1405) founded the Timurid Empire with its capital in Samarkand and defeated Bayezid I at Ankara in 1402.",
                url="https://en.wikipedia.org/wiki/Timur",
                source="en.wikipedia.org",
                provider="live_web",
                trust_tier="trusted",
            ),
        ]
        kept, rejected, ok, _reason = so.evaluate_evidence_sufficiency(
            "Amir Temur Samarqand haqida",
            hits,
            knowledge_lane="general_rag",
        )
        self.assertTrue(ok)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].source, "en.wikipedia.org")
        self.assertTrue(any(r.get("reason") == "low_quality_boilerplate" for r in rejected))

    def test_dedupe_cross_domain_near_duplicate_and_consensus_boost(self):
        shared_text = (
            "Amir Temur 1336-yilda Kesh shahrida tug'ilgan va 1370-yilda Movarounnahr hukmdoriga aylangan. "
            "U Samarqandni yirik ilm-fan va me'morchilik markaziga aylantirgan."
        )
        h_a = so.SearchHit(
            title="Amir Temur tarixi",
            snippet=shared_text,
            url="https://site-a.example/amir-temur",
            source="site-a.example",
            provider="live_web",
            trust_tier="web",
            relevance_score=0.72,
        )
        # Boshqa domen, lekin deyarli bir xil ko'chirilgan matn + boshqa provayder -> birlashib konsensus bonusi olishi kerak
        h_b = so.SearchHit(
            title="Amir Temur tarixi (arxiv)",
            snippet=shared_text + " Registon va Go'ri Amir uning davri bilan bog'liq.",
            url="https://mirror-b.example/temur-copy",
            source="mirror-b.example",
            provider="ephemeral_deep",
            trust_tier="web",
            relevance_score=0.74,
        )
        h_c = so.SearchHit(
            title="Anqara jangi 1402",
            snippet="1402-yil iyul oyida Anqara yaqinida Amir Temur va Usmonli sultoni Boyazid I qo'shinlari to'qnashgan.",
            url="https://uz.wikipedia.org/wiki/Anqara_jangi",
            source="uz.wikipedia.org",
            provider="live_web",
            trust_tier="trusted",
            relevance_score=0.78,
        )
        ranked = so.dedupe_and_rank_hits([h_a, h_b, h_c], max_results=3)
        # h_a va h_b bitta hitga birlashgani uchun faqat 2 ta natija qoladi
        self.assertEqual(len(ranked), 2)
        merged_hit = next(h for h in ranked if "mirror-b" in h.url or "site-a" in h.url)
        self.assertIn("Go'ri Amir", merged_hit.snippet)

    def test_pack_hits_suppresses_paraphrased_duplicate_sentences(self):
        hits = [
            {
                "title": "Amir Temur",
                "source": "uz.wikipedia.org",
                "snippet": (
                    "Amir Temur 1336-yilda Kesh yaqinidagi Xo'ja Ilg'or qishlog'ida tug'ilgan. "
                    "1402-yilda Anqara jangida Usmonli sultoni Boyazid I ni mag'lub etgan."
                ),
            },
            {
                "title": "Timur (Mirror)",
                "source": "tarix.example",
                "snippet": (
                    "1336-yilda Kesh yaqinidagi Xo'ja Ilg'or qishlog'ida Amir Temur tug'ilgan. "
                    "Samarqandda Bibixonim masjidi va Go'ri Amir maqbarasi bunyod etilgan."
                ),
            },
        ]
        packed = swc.pack_hits_to_token_budget("Amir Temur 1336 1402 Samarqand", hits, max_tokens=500)
        self.assertLessEqual(swc.estimate_uzbek_tokens(packed), 500)
        # "Xo'ja Ilg'or" faqat 1 marta chiqishi kerak (so'z tartibi o'zgargan parafraz dublikat kesiladi!)
        self.assertEqual(packed.lower().count("xo'ja ilg'or"), 1)
        # Ikkinchi manbadagi yangi fakt ("Bibixonim") saqlanib qoladi!
        self.assertIn("Bibixonim", packed)


class TestQuantitativeIRBenchmark(unittest.TestCase):
    def test_offline_rag_benchmark_mrr_and_ndcg(self):
        orag.init_offline_rag_db()
        benchmark_cases = [
            ("Amir Temur kim bo'lgan?", "temur"),
            ("Амир Темур ҳақида", "temur"),
            ("Al-Xorazmiy algebra asari", "xorazmiy"),
            ("Ал-Хоразмий ким?", "xorazmiy"),
            ("Mirzo Ulug'bek Ziji Ko'ragoniy", "ulug"),
            ("Alisher Navoiy Xamsa asari", "navoiy"),
            ("Ibn Sino Tib qonunlari", "sino"),
            ("JavaScript event loop microtask", "event loop"),
        ]
        mrrs = []
        ndcgs = []
        for q, expected_substr in benchmark_cases:
            hits = orag.search_offline_rag(q, top_k=3)
            retrieved_ids = [
                "REL" if expected_substr in f"{h.get('title', '')} {h.get('content', '')}".lower() else f"IRR-{idx}"
                for idx, h in enumerate(hits)
            ]
            metrics = ir.evaluate_ir_metrics(retrieved_ids, {"REL"}, k=3)
            mrrs.append(metrics["mrr"])
            ndcgs.append(metrics["ndcg_at_k"])

        mean_mrr = sum(mrrs) / len(mrrs)
        mean_ndcg = sum(ndcgs) / len(ndcgs)
        self.assertGreaterEqual(mean_mrr, 0.90, f"Mean MRR={mean_mrr:.3f} < 0.90 (mrrs={mrrs})")
        self.assertGreaterEqual(mean_ndcg, 0.85, f"Mean nDCG@3={mean_ndcg:.3f} < 0.85 (ndcgs={ndcgs})")


if __name__ == "__main__":
    unittest.main()
