import unittest

import app as app_mod
import pipeline_router as pr
import search_orchestrator as so
import session_web_cache as swc
import web_search as ws


class SearchRagUzbekClarityTests(unittest.TestCase):
    def test_strip_meta_instructions_and_usmoniylar_abdulhamid_mapping(self):
        raw_query = (
            "Abdulhamid II davrida o'ta murakkab davr bo'lganmi usmoniylar uchun "
            "bundan keyin ottomon emas usmoniylar deb ayt"
        )
        cleaned = ws.strip_user_meta_instructions_for_search(raw_query)
        self.assertNotIn("bundan keyin", cleaned.lower())
        self.assertNotIn("ottomon emas", cleaned.lower())
        self.assertIn("abdulhamid", cleaned.lower())
        self.assertIn("usmoniylar", cleaned.lower())

        en_q = ws._build_english_fallback_query(raw_query)
        self.assertIn("Abdul Hamid", en_q)
        self.assertIn("Ottoman", en_q)
        self.assertNotIn("bundan", en_q.lower())
        self.assertNotIn("ottomon", en_q.lower())

        uz_q = ws._build_uz_wiki_search_query(raw_query)
        self.assertNotIn("bundan", uz_q.lower())
        self.assertIn("abdulhamid", uz_q.lower())

    def test_evidence_gate_rejects_tangential_distractors_and_keeps_primary(self):
        query = (
            "Abdulhamid II davrida o'ta murakkab davr bo'lganmi usmoniylar uchun "
            "bundan keyin ottomon emas usmoniylar deb ayt"
        )
        raw_hits = [
            {
                "title": "Abdul Hamid II - Wikipedia",
                "url": "https://en.wikipedia.org/wiki/Abdul_Hamid_II",
                "source": "en.wikipedia.org",
                "snippet": (
                    "Abdul Hamid II was the 34th sultan of the Ottoman Empire from 1876 to 1909. "
                    "His reign saw the Russo-Turkish War, debt crisis, constitutional suspension, "
                    "and major telegraph and railway modernization reforms."
                ),
            },
            {
                "title": "Sultanate of Oman - History",
                "url": "https://example.org/oman-history",
                "source": "example.org",
                "snippet": (
                    "Oman is a sultanate on the southeastern coast of the Arabian Peninsula "
                    "ruled by the Al Said dynasty with maritime trade routes."
                ),
            },
            {
                "title": "Hamidian era reforms - Britannica",
                "url": "https://www.britannica.com/biography/Abdulhamid-II",
                "source": "britannica.com",
                "snippet": (
                    "Abdulhamid II ruled the Ottoman Empire during a period of severe financial debt, "
                    "territorial losses in the Balkans, and the Young Turk Revolution of 1908."
                ),
            },
        ]
        search_hits = [so._hit_from_raw(h, provider="test") for h in raw_hits]
        search_hits = [h for h in search_hits if h is not None]
        kept, rejected, ok, _reason = so.evaluate_evidence_sufficiency(
            query,
            search_hits,
            knowledge_lane="general_rag",
        )
        self.assertTrue(ok)
        kept_titles = [h.title for h in kept]
        self.assertTrue(any("Abdul Hamid II" in t for t in kept_titles))
        self.assertFalse(any("Oman" in t for t in kept_titles))
        self.assertTrue(any("Oman" in str(r.get("title", "")) for r in rejected))

    def test_article_extraction_heading_diversity_and_disambiguation_filter(self):
        article = (
            "This article is about the Ottoman sultan. For other uses, see Abdulhamid (disambiguation).\n\n"
            "## Early Reign and Crisis\n"
            "Abdul Hamid II became sultan of the Ottoman Empire in 1876 amid severe financial bankruptcy "
            "and the Russo-Turkish War of 1877-1878, which caused heavy territorial losses in the Balkans.\n\n"
            "## Economic and Infrastructure Reforms\n"
            "Despite fiscal pressure under the Ottoman Public Debt Administration, Abdul Hamid II expanded "
            "the Hejaz Railway, telegraph networks, and modern state schools across the empire.\n\n"
            "## Political Opposition and Deposition\n"
            "His suspension of the 1876 constitution sparked the Young Turk movement, culminating in the "
            "1908 Constitutional Revolution and his deposition in 1909.\n"
        )
        passages, _section = swc.extract_relevant_passages_from_article(
            article,
            "Abdulhamid II davri usmoniylar inqiroz va islohotlar",
            article_title="Abdul Hamid II",
            max_chars=1600,
        )
        self.assertGreater(len(passages), 400)
        self.assertLessEqual(len(passages), 1650)
        self.assertIn("Russo-Turkish War", passages)
        self.assertIn("Hejaz Railway", passages)
        self.assertIn("Young Turk", passages)

        packed = swc.pack_hits_to_token_budget(
            "Abdulhamid II usmoniylar inqiroz islohotlar",
            [
                {
                    "title": "Abdul Hamid II",
                    "source": "en.wikipedia.org",
                    "url": "https://en.wikipedia.org/wiki/Abdul_Hamid_II",
                    "snippet": (
                        "This article is about the 34th Ottoman sultan. "
                        "For other uses, see Abdul Hamid. "
                        "Abdul Hamid II ruled the Ottoman Empire from 1876 to 1909 during a period of crisis. "
                        "The Russo-Turkish War of 1877-1878 led to major territorial losses in the Balkans. "
                        "He founded the Hejaz Railway and modernized telegraph and education systems. "
                        "The Young Turk Revolution restored the constitution in 1908 and ended his rule in 1909."
                    ),
                },
                {
                    "title": "Ottoman Public Debt Administration",
                    "source": "britannica.com",
                    "url": "https://www.britannica.com/topic/Ottoman-Public-Debt-Administration",
                    "snippet": (
                        "Established in 1881 during Abdul Hamid II's reign to manage foreign debt. "
                        "European creditors collected key imperial tax revenues while the empire stabilized borrowing. "
                        "Fiscal constraints shaped military and administrative reforms throughout the late 19th century."
                    ),
                },
            ],
            max_tokens=900,
        )
        self.assertLessEqual(swc.estimate_uzbek_tokens(packed), 900)
        self.assertNotIn("This article is about", packed)
        self.assertNotIn("For other uses", packed)
        self.assertIn("Hejaz Railway", packed)
        self.assertIn("Ottoman Public Debt Administration", packed)

    def test_session_topic_digests_relevance_filter_blocks_cross_topic_bleed(self):
        sid = "test_topic_bleed_guard_sid"
        swc.delete_session_web_cache(sid)
        try:
            swc.store_session_web_hits(
                sid,
                query="Ummon sultonligi poytaxti va tarixi",
                hits=[
                    {
                        "title": "Oman",
                        "source": "en.wikipedia.org",
                        "url": "https://en.wikipedia.org/wiki/Oman",
                        "snippet": "Oman is an Arab country on the southeastern coast of the Arabian Peninsula. Muscat is its capital.",
                    }
                ],
            )
            swc.store_session_web_hits(
                sid,
                query="Abdulhamid II Usmoniylar imperiyasi",
                hits=[
                    {
                        "title": "Abdul Hamid II",
                        "source": "en.wikipedia.org",
                        "url": "https://en.wikipedia.org/wiki/Abdul_Hamid_II",
                        "snippet": "Abdul Hamid II was the 34th sultan of the Ottoman Empire who ruled from 1876 to 1909.",
                    }
                ],
            )
            filtered = swc.get_session_topic_digests(
                sid,
                max_items=3,
                relevance_query="Abdulhamid II Usmoniylar davrida nima bo'lgan",
            )
            self.assertIn("Abdul Hamid II", filtered)
            self.assertNotIn("Oman", filtered)

            unrelated = swc.get_session_topic_digests(
                sid,
                max_items=3,
                relevance_query="Python asyncio event loop qanday ishlaydi",
            )
            self.assertEqual(unrelated, "")
        finally:
            swc.delete_session_web_cache(sid)

    def test_uzbek_safe_decoding_prompt_budget_and_reconciler(self):
        self.assertLessEqual(len(pr.STATIC_LAYER1_SYSTEM_PROMPT), 1850)
        self.assertIn("qo'shimchalarni to'g'ri", pr.STATIC_LAYER1_SYSTEM_PROMPT)
        self.assertLessEqual(app_mod.GEN_REPEAT_PENALTY, 1.08)
        self.assertLessEqual(app_mod.GEN_PROSE_REPEAT_PENALTY, 1.05)
        self.assertLessEqual(app_mod.GEN_PROSE_PRESENCE_PENALTY, 0.03)
        self.assertEqual(app_mod.GEN_PROSE_FREQUENCY_PENALTY, 0.0)
        self.assertEqual(app_mod.GEN_REPEAT_LAST_N, 64)

        reconciled = pr.verify_and_reconcile_grounding_sources(
            "Abdulhamid II davri",
            rag_hits=[{"title": "Eski qisman matn", "confidence": 72.0}],
            web_hits=[
                {"source": "en.wikipedia.org", "title": "Abdul Hamid II", "snippet": "Ottoman sultan"},
                {"source": "britannica.com", "title": "Abdulhamid II", "snippet": "Ottoman Empire"},
            ],
            knowledge_lane="general_rag",
        )
        self.assertTrue(reconciled["drop_stale_rag"])


if __name__ == "__main__":
    unittest.main()
