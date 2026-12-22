import json
import os
import sys
import tempfile
import unittest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import chat_memory as cm
import search_orchestrator as so
import session_web_cache as swc
import web_search as ws
import wikidata_provider as wdp


class TestPhase2SearchCacheWikidata(unittest.TestCase):
    def test_01_wikidata_provider_structured_facts_and_lane_skip(self):
        calls = []

        def fake_http(url, *, timeout=2.0):
            calls.append(url)
            if "wbsearchentities" in url:
                return json.dumps({
                    "search": [
                        {
                            "id": "Q999999",
                            "label": "Red Sultan (disambiguation)",
                            "description": "Wikimedia disambiguation page",
                        },
                        {
                            "id": "Q134817",
                            "label": "Abdul Hamid II",
                            "description": "Sultan of the Ottoman Empire from 1876 to 1909",
                        },
                    ]
                })
            if "wbgetentities" in url:
                return json.dumps({
                    "entities": {
                        "Q134817": {
                            "labels": {
                                "uz": {"value": "Abdulhamid II"},
                                "en": {"value": "Abdul Hamid II"},
                            },
                            "descriptions": {
                                "uz": {"value": "Usmoniylar imperiyasining 34-sultoni"},
                                "en": {"value": "34th Sultan of the Ottoman Empire"},
                            },
                            "aliases": {
                                "en": [{"value": "Red Sultan"}, {"value": "Abdulhamid II"}],
                                "uz": [{"value": "Qizil Sulton"}],
                            },
                            "claims": {
                                "P569": [{"mainsnak": {"datavalue": {"value": {"time": "+1842-09-21T00:00:00Z"}}}}],
                                "P570": [{"mainsnak": {"datavalue": {"value": {"time": "+1918-02-10T00:00:00Z"}}}}],
                            },
                        }
                    }
                })
            return ""

        # live_news and tech_rag MUST skip Wikidata with 0 HTTP calls
        self.assertEqual(
            wdp.wikidata_search_provider("bugungi dollar kursi", knowledge_lane="live_news", http_get_fn=fake_http),
            [],
        )
        self.assertEqual(
            wdp.wikidata_search_provider("Python FastAPI async", knowledge_lane="tech_rag", http_get_fn=fake_http),
            [],
        )
        self.assertEqual(len(calls), 0)

        hits = wdp.wikidata_search_provider(
            "Usmoniylar imperiyasida qizil sulton kim edi?",
            knowledge_lane="general_rag",
            max_results=2,
            http_get_fn=fake_http,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["source"], "wikidata.org")
        self.assertIn("Abdulhamid II", hits[0]["title"])
        self.assertIn("Q134817", hits[0]["url"])
        self.assertIn("1842-09-21", hits[0]["snippet"])
        self.assertIn("1918-02-10", hits[0]["snippet"])
        self.assertIn("Qizil Sulton", hits[0]["snippet"])

    def test_02_targeted_in_article_passage_retrieval_jumps_to_missing_target_section(self):
        article = (
            "Umar ibn al-Khattab (c. 584 – 644) was the second Rashidun caliph. "
            "He succeeded Abu Bakr and became one of the most influential rulers in Islamic history.\n\n"
            "== Early life ==\n"
            "Umar was born in Mecca to the Banu Adi clan of the Quraysh tribe. "
            "In his youth he was a skilled wrestler, orator, and merchant travelling across Arabia.\n\n"
            "== Conversion to Islam ==\n"
            "Umar converted to Islam in 616 after hearing verses of the Quran recited by his sister.\n\n"
            "== Military expansion ==\n"
            "Under Caliph Umar, the Rashidun armies expanded rapidly into the Levant and Persia. "
            "Following the siege in 636–637, Patriarch Sophronius surrendered Jerusalem directly to Caliph Umar in April 637, "
            "bringing Jerusalem under Rashidun control with Umar's Assurance of safety.\n\n"
            "== References ==\n"
            "Smith 2001, Jerusalem bibliography and citations.\n"
        )
        passage, sec = swc.extract_relevant_passages_from_article(
            article,
            "quddus umar ibn hattob nazoratiga o'tganmi",
            article_title="Umar",
            max_chars=700,
        )
        self.assertEqual(sec, "Military expansion")
        self.assertIn("second Rashidun caliph", passage)
        self.assertIn("Jerusalem", passage)
        self.assertIn("637", passage)
        self.assertNotIn("skilled wrestler", passage)
        self.assertNotIn("Smith 2001", passage)

    def test_03_english_fallback_strips_uzbek_inflections_and_gate_prunes_mosques(self):
        q = "quddus umar ibn hattob nazoratiga o'tganmi"
        en_q = ws._build_english_fallback_query(q)
        self.assertIn("Jerusalem", en_q)
        self.assertIn("Umar", en_q)
        self.assertNotIn("nazoratiga", en_q.lower())
        self.assertNotIn("o'tganmi", en_q.lower())

        hits = [
            so.SearchHit(
                title="First Muslim conquest of Jerusalem",
                snippet="In April 637, Caliph Umar travelled to Jerusalem to receive the surrender of the city.",
                url="https://en.wikipedia.org/wiki/First_Muslim_conquest_of_Jerusalem",
                source="en.wikipedia.org",
                trust_tier="trusted",
            ),
            so.SearchHit(
                title="Umar",
                snippet="Umar ibn al-Khattab (c. 584–644) was the second Rashidun caliph who received Jerusalem in 637.",
                url="https://en.wikipedia.org/wiki/Umar",
                source="en.wikipedia.org",
                trust_tier="trusted",
            ),
            so.SearchHit(
                title="Hazrat Umar masjidi (Toshkent)",
                snippet="Hazrat Umar ibn Hattob nomidagi masjid Toshkent viloyatida joylashgan.",
                url="https://uz.wikipedia.org/wiki/Hazrat_Umar_masjidi",
                source="uz.wikipedia.org",
                trust_tier="trusted",
            ),
            so.SearchHit(
                title="Umar ibn al-Khattab Mosque",
                snippet="The Mosque of Umar ibn al-Khattab is a mosque.",
                url="https://en.wikipedia.org/wiki/Umar_ibn_al-Khattab_Mosque",
                source="en.wikipedia.org",
                trust_tier="trusted",
            ),
        ]
        kept, rejected, ok, _ = so.evaluate_evidence_sufficiency(q, hits, knowledge_lane="general_rag")
        self.assertTrue(ok)
        kept_titles = [h.title for h in kept]
        self.assertIn("First Muslim conquest of Jerusalem", kept_titles)
        self.assertIn("Umar", kept_titles)
        self.assertNotIn("Hazrat Umar masjidi (Toshkent)", kept_titles)
        self.assertNotIn("Umar ibn al-Khattab Mosque", kept_titles)
        self.assertGreaterEqual(len(rejected), 2)

    def test_04_isolated_session_web_cache_fts5_ttl_migration_delete_and_bleed_guard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_session_cache.db")
            now = 1_700_000_000.0

            stored = swc.store_session_web_hits(
                "chat-alpha",
                [
                    {
                        "title": "First Muslim conquest of Jerusalem",
                        "url": "https://en.wikipedia.org/wiki/First_Muslim_conquest_of_Jerusalem",
                        "snippet": (
                            "Between 636 and 637, the Rashidun Caliphate took Jerusalem from the Byzantine Empire. "
                            "Patriarch Sophronius surrendered Jerusalem to Caliph Umar ibn al-Khattab in April 637."
                        ),
                        "source": "en.wikipedia.org",
                        "trust_tier": "trusted",
                        "section": "Surrender",
                    }
                ],
                knowledge_lane="general_rag",
                db_path=db_path,
                now_ts=now,
            )
            self.assertEqual(stored, 1)

            # 1) Cross-lingual follow-up query hits FTS5 cache cleanly
            hits = swc.query_session_web_chunks(
                "chat-alpha",
                "Quddus qaysi yilda Umar ibn Hattobga taslim bo'lgan?",
                knowledge_lane="general_rag",
                db_path=db_path,
                now_ts=now + 60,
            )
            self.assertEqual(len(hits), 1)
            self.assertIn("637", hits[0]["snippet"])

            # 2) Unrelated topic MUST NOT bleed from session cache
            bleed = swc.query_session_web_chunks(
                "chat-alpha",
                "Amir Temur 1402 Anqara jangi",
                knowledge_lane="general_rag",
                db_path=db_path,
                now_ts=now + 60,
            )
            self.assertEqual(bleed, [])

            # 3) Live news TTL expires after 300s
            swc.store_session_web_hits(
                "chat-alpha",
                [
                    {
                        "title": "Dollar kursi 12 850 so'm",
                        "url": "https://cbu.uz/oz/arkhiv-kursov-valyut/json/",
                        "snippet": "1 USD = 12 850 UZS",
                        "source": "cbu.uz",
                        "trust_tier": "official_api",
                    }
                ],
                knowledge_lane="live_news",
                db_path=db_path,
                now_ts=now,
            )
            fresh_news = swc.query_session_web_chunks(
                "chat-alpha",
                "dollar kursi",
                knowledge_lane="live_news",
                db_path=db_path,
                now_ts=now + 100,
            )
            self.assertEqual(len(fresh_news), 1)
            stale_news = swc.query_session_web_chunks(
                "chat-alpha",
                "dollar kursi",
                knowledge_lane="live_news",
                db_path=db_path,
                now_ts=now + 400,
            )
            self.assertEqual(stale_news, [])

            # 4) Migration preserves chunks in project session; deleting old chat leaves project intact
            moved = swc.migrate_session_web_cache("chat-alpha", "project_42", db_path=db_path)
            self.assertGreaterEqual(moved, 1)
            deleted = swc.delete_session_web_cache("chat-alpha", db_path=db_path)
            self.assertGreaterEqual(deleted, 1)

            self.assertEqual(
                swc.query_session_web_chunks("chat-alpha", "Quddus Umar 637", db_path=db_path, now_ts=now + 60),
                [],
            )
            proj_hits = swc.query_session_web_chunks("project_42", "Quddus Umar 637", db_path=db_path, now_ts=now + 60)
            self.assertEqual(len(proj_hits), 1)

    def test_05_token_budget_packer_enforces_500_token_limit_and_dedups_sentences(self):
        long_filler = " ".join(f"Background sentence number {i} without target entities." for i in range(40))
        hits = [
            {
                "title": "Battle of Ankara",
                "url": "https://en.wikipedia.org/wiki/Battle_of_Ankara",
                "source": "en.wikipedia.org",
                "snippet": (
                    "The Battle of Ankara was fought on 20 July 1402 between Timur and Ottoman Sultan Bayezid I. "
                    + long_filler
                    + " Timur decisively defeated Bayezid I and captured him in 1402."
                ),
            },
            {
                "title": "Timur",
                "url": "https://en.wikipedia.org/wiki/Timur",
                "source": "en.wikipedia.org",
                "snippet": (
                    "The Battle of Ankara was fought on 20 July 1402 between Timur and Ottoman Sultan Bayezid I. "
                    "Timur founded the Timurid Empire in 1370 and led campaigns across Central Asia and Anatolia."
                ),
            },
        ]
        packed = swc.pack_hits_to_token_budget(
            "1402 Anqara jangi Amir Temur Boyazid",
            hits,
            max_tokens=500,
            count_tokens_fn=swc.estimate_uzbek_tokens,
        )
        self.assertTrue(packed.startswith("<web_context>"))
        self.assertTrue(packed.endswith("</web_context>"))
        self.assertLessEqual(swc.estimate_uzbek_tokens(packed), 515)
        self.assertIn("20 July 1402", packed)
        self.assertIn("Timurid Empire", packed)
        # Duplicate sentence across two hits appears only once
        self.assertEqual(packed.count("Battle of Ankara was fought on 20 July 1402"), 1)

    def test_06_chat_memory_strips_stray_web_context_from_history(self):
        prior = [
            {
                "role": "user",
                "content": "Quddus haqida ayt\n\n<web_context>\n- Old stale web context\n</web_context>",
            },
            {
                "role": "assistant",
                "content": "<think>internal</think>Quddus 637-yilda xalifa Umar ibn Xattob davrida fath qilingan.",
            },
            {
                "role": "user",
                "content": "<tool_response name=\"web_search\">\n- Stale tool block\n</tool_response>\n\nYana tafsilot ber",
            },
        ]
        cleaned = cm.build_smart_chat_history(prior, current_user_query="Boshqa savol")
        joined = "\n".join(m["content"] for m in cleaned)
        self.assertNotIn("<web_context>", joined)
        self.assertNotIn("Old stale web context", joined)
        self.assertNotIn("<tool_response", joined)
        self.assertNotIn("Stale tool block", joined)
        self.assertIn("Quddus haqida ayt", joined)
        self.assertIn("637-yilda", joined)


if __name__ == "__main__":
    unittest.main()
