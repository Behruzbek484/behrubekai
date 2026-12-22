import unittest

import pipeline_router as pr
import search_orchestrator as so
import web_search as ws


class TestEntityConsistencyAndRouting(unittest.TestCase):
    def test_disambiguation_page_is_rejected_without_hardcoded_names(self):
        hit = so.SearchHit(
            title="Alimov",
            snippet="Alimov atamasi bir necha ma'noni anglatishi mumkin: Nodir Alimov, Sardor Alimov.",
            url="https://uz.wikipedia.org/wiki/Alimov",
            source="uz.wikipedia.org",
            trust_tier="trusted",
        )
        kept, rejected, ok, reason = so.evaluate_evidence_sufficiency(
            "Nodir Alimov kim", [hit], knowledge_lane="general_rag"
        )
        self.assertFalse(ok)
        self.assertEqual(len(kept), 0)
        self.assertEqual(rejected[0]["reason"], "disambiguation_page")
        self.assertEqual(reason, "all_hits_rejected_as_off_topic")

    def test_arbitrary_person_name_mismatch_and_conflicting_given_name(self):
        query = "Nodir Alimov kim"
        wrong_last = so.SearchHit(
            title="Nodir Karimov",
            snippet="Nodir Karimov — yozuvchi va tarjimon.",
            url="https://uz.wikipedia.org/wiki/Nodir_Karimov",
            source="uz.wikipedia.org",
            trust_tier="trusted",
        )
        wrong_first = so.SearchHit(
            title="Sardor Alimov",
            snippet="Sardor Alimov — sportchi.",
            url="https://uz.wikipedia.org/wiki/Sardor_Alimov",
            source="uz.wikipedia.org",
            trust_tier="trusted",
        )
        wrong_news = so.SearchHit(
            title="Sardor Alimov yangi loyihani taqdim etdi",
            snippet="Toshkentda konferensiya bo'lib o'tdi.",
            url="https://kun.uz/news/2026/01/01/alimov",
            source="kun.uz",
            trust_tier="trusted",
        )
        comma_news = so.SearchHit(
            title="Turnirda Karimov mag'lub bo'ldi, Alimov finalga chiqdi",
            snippet="Barcha ishtirokchilar ajoyib o'yin ko'rsatdi.",
            url="https://daryo.uz/2026/01/02/turnir",
            source="daryo.uz",
            trust_tier="trusted",
        )
        kept, rejected, ok, _ = so.evaluate_evidence_sufficiency(
            query, [wrong_last, wrong_first, wrong_news, comma_news], knowledge_lane="general_rag"
        )
        rej_map = {r["title"]: r["reason"] for r in rejected}
        self.assertEqual(rej_map.get("Nodir Karimov"), "entity_name_mismatch")
        self.assertEqual(rej_map.get("Sardor Alimov"), "entity_name_mismatch")
        self.assertEqual(rej_map.get("Sardor Alimov yangi loyihani taqdim etdi"), "conflicting_given_name")
        # Comma-separated surname mention must NOT be falsely rejected as a conflicting given name
        self.assertTrue(ok)
        self.assertEqual([h.title for h in kept], [comma_news.title])

    def test_1972_unrelated_chess_wiki_rejected_for_person_query(self):
        query = "javohir sindarov shaxmat tojini nechanchi sanada qo'lga kiritdi"
        stale_1972 = so.SearchHit(
            title="Shaxmat boʻyicha 1972-yilgi jahon chempionati",
            snippet="1972-yilda Reykyavikda bo'lib o'tgan shaxmat bo'yicha jahon chempionati.",
            url="https://uz.wikipedia.org/wiki/Shaxmat_bo%CA%BByicha_1972-yilgi_jahon_chempionati",
            source="uz.wikipedia.org",
            trust_tier="trusted",
        )
        valid_wiki = so.SearchHit(
            title="Javokhir Sindarov",
            snippet="Javokhir Sindarov is an Uzbek chess grandmaster.",
            url="https://en.wikipedia.org/wiki/Javokhir_Sindarov",
            source="en.wikipedia.org",
            trust_tier="trusted",
        )
        kept, rejected, ok, _ = so.evaluate_evidence_sufficiency(
            query, [stale_1972, valid_wiki], knowledge_lane="general_rag"
        )
        self.assertTrue(ok)
        self.assertEqual([h.title for h in kept], ["Javokhir Sindarov"])
        self.assertEqual(rejected[0]["reason"], "entity_name_mismatch")

    def test_missing_primary_event_anchor_rejected(self):
        query = "2025-yilgi Oskar eng yaxshi film g'olibi qaysi?"
        no_oscar = so.SearchHit(
            title="Chasing The Gold: How Did That Win Best Film Editing (2025)?",
            snippet="Analysis of 2025 film editing contenders.",
            url="https://insessionfilm.com/best-film-editing-2025",
            source="insessionfilm.com",
            trust_tier="web",
        )
        valid_oscar = so.SearchHit(
            title="Academy Award for Best Picture",
            snippet="The Academy Award for Best Picture (Oscars) 2025 winner was Anora.",
            url="https://en.wikipedia.org/wiki/Academy_Award_for_Best_Picture",
            source="en.wikipedia.org",
            trust_tier="trusted",
        )
        kept, rejected, ok, _ = so.evaluate_evidence_sufficiency(
            query, [no_oscar, valid_oscar], knowledge_lane="general_rag"
        )
        self.assertTrue(ok)
        self.assertEqual([h.title for h in kept], ["Academy Award for Best Picture"])
        self.assertEqual(rejected[0]["reason"], "missing_primary_event_anchor")

    def test_routing_current_datetime_and_entity_correction(self):
        dt_route = pr.route_user_request("bugun qaysi sana?")
        self.assertEqual(dt_route.mode, "simple_chat")
        self.assertFalse(dt_route.use_rag)
        self.assertEqual(dt_route.skip_rag_reason, "intent:current_datetime_direct")

        time_route = pr.route_user_request("hozir soat necha?")
        self.assertEqual(time_route.mode, "simple_chat")
        self.assertFalse(time_route.use_rag)

        corr_route = pr.route_user_request("men senga Hayot Shamsiddinov dedim faxriddin emas")
        self.assertNotEqual(corr_route.mode, "simple_chat")
        self.assertEqual(corr_route.normalized_rag_query, "hayot shamsiddinov")

    def test_user_excluded_entity_rejected_in_evidence_gate(self):
        query = "men senga Hayot Shamsiddinov dedim faxriddin emas"
        excluded_hit = so.SearchHit(
            title="Faxriddin Shamsiddinov",
            snippet="Faxriddin Shamsiddinov haqida maqola.",
            url="https://uz.wikipedia.org/wiki/Faxriddin_Shamsiddinov",
            source="uz.wikipedia.org",
            trust_tier="trusted",
        )
        kept, rejected, ok, _ = so.evaluate_evidence_sufficiency(
            query, [excluded_hit], knowledge_lane="general_rag"
        )
        self.assertFalse(ok)
        self.assertEqual(len(kept), 0)
        self.assertEqual(rejected[0]["reason"], "user_excluded_entity")

    def test_english_fallback_query_strips_uzbek_fillers(self):
        en_chess = ws._build_english_fallback_query(
            "javohir sindarov shaxmat tojini nechanchi sanada qo'lga kiritdi"
        )
        self.assertNotIn("toji", en_chess.lower())
        self.assertNotIn("nechanchi", en_chess.lower())
        self.assertIn("chess", en_chess.lower())
        self.assertIn("title", en_chess.lower())

        en_oscar = ws._build_english_fallback_query(
            "2025-yilgi Oskar eng yaxshi film g'olibi qaysi?"
        )
        self.assertIn("oscar", en_oscar.lower())
        self.assertIn("2025", en_oscar)

    def test_disambiguation_filtered_in_wikipedia_api(self):
        import json

        orig_get_text = ws._http_get_text
        try:
            def fake_get_text(url, timeout=3.0, max_bytes=180_000, user_agent=""):
                payload = {
                    "query": {
                        "search": [
                            {"pageid": 1, "title": "Alimov", "snippet": "bir necha ma'noni anglatishi mumkin"},
                            {"pageid": 2, "title": "Nodir Alimov", "snippet": "Nodir Alimov — olim"},
                        ],
                        "pages": {
                            "1": {
                                "pageid": 1,
                                "index": 1,
                                "title": "Alimov",
                                "extract": "Alimov atamasi bir necha ma'noni anglatishi mumkin.",
                            },
                            "2": {
                                "pageid": 2,
                                "index": 2,
                                "title": "Nodir Alimov",
                                "extract": "Nodir Alimov — olim va professor.",
                            },
                        },
                    }
                }
                return json.dumps(payload)

            ws._http_get_text = fake_get_text
            res = ws._search_wikipedia_api("Nodir Alimov", lang="uz", max_results=3)
            titles = [r["title"] for r in res]
            self.assertNotIn("Alimov", titles)
            self.assertIn("Nodir Alimov", titles)
        finally:
            ws._http_get_text = orig_get_text


if __name__ == "__main__":
    unittest.main()
