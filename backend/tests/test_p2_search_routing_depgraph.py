import os
import sys
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import ephemeral_search
import web_search
import pipeline_router
import workspace_context
import sql_engine


class TestP2SearchRoutingDepGraph(unittest.TestCase):
    def test_ephemeral_search_normalize_url_and_quoted_title(self):
        q1 = 'en.wikipedia.org dagi "46th Chess Olympiad" maqolasiga asoslanib g\'oliblarni sanab ber'
        self.assertEqual(ephemeral_search.normalize_search_query(q1), "46th Chess Olympiad")

        q2 = "https://uz.wikipedia.org/wiki/Amir_Temur haqida ma'lumot ber"
        self.assertIn("Amir Temur", ephemeral_search.normalize_search_query(q2))

        q3 = "kun.uz saytida Toshkent metro yangiliklari"
        norm3 = ephemeral_search.normalize_search_query(q3)
        self.assertNotIn("kun.uz", norm3.lower())
        self.assertIn("Toshkent", norm3)

    def test_web_search_preserves_urban_and_historical_nouns_and_wave2_ddg_fallback(self):
        q_street = "Toshkentdagi Amir Temur shoh ko'chasi qayerda joylashgan?"
        built_street = web_search._build_uz_wiki_search_query(q_street)
        self.assertIn("Amir", built_street)
        self.assertIn("Temur", built_street)
        self.assertTrue("ko'cha" in built_street.lower() or "shoh" in built_street.lower())

        q_hist = "Temuriylar davri me'morchiligi va madrasalari haqida"
        built_hist = web_search._build_uz_wiki_search_query(q_hist)
        self.assertIn("Temuriylar", built_hist)

        # Wave-2 fallback calls _search_duckduckgo_lite when wave-1 returns empty
        with patch.object(web_search, "_search_uz_wikipedia_api", return_value=[]), \
             patch.object(web_search, "_search_en_wikipedia_api", return_value=[]), \
             patch.object(web_search, "_search_ru_wikipedia_api", return_value=[]), \
             patch.object(web_search, "_search_google_news_rss", return_value=[]), \
             patch.object(web_search, "_search_uz_oav_rss", return_value=[]), \
             patch.object(web_search, "_search_duckduckgo_lite", return_value=[{
                 "title": "Amir Temur Avenue",
                 "snippet": "Amir Temur shoh ko'chasi Toshkent markazida joylashgan.",
                 "url": "https://en.wikipedia.org/wiki/Amir_Temur_Avenue",
                 "domain": "en.wikipedia.org",
             }]) as mock_ddg:
            res_web = web_search.live_web_search("Toshkent Amir Temur shoh ko'chasi tarixi", max_results=2)
            self.assertTrue(mock_ddg.called)
            hits = res_web.get("results", [])
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["domain"], "en.wikipedia.org")

    def test_verify_and_reconcile_grounding_sources_ephemeral_domain_and_year_conflict(self):
        # Ephemeral search hits with "source": "wikipedia-uz" must be recognized as trusted uz.wikipedia.org
        ephemeral_hits = [
            {
                "title": "Buxoro amirligi",
                "snippet": "Buxoro amirligi 1756-yilda tashkil topgan davlat. Temuriylar Sulolasi davridan keyin.",
                "url": "https://uz.wikipedia.org/wiki/Buxoro_amirligi",
                "source": "wikipedia-uz",
            }
        ]
        res = pipeline_router.verify_and_reconcile_grounding_sources(
            "Buxoro amirligi asoschisi kim, ism-familiyasini ayt?",
            [],
            ephemeral_hits,
        )
        self.assertEqual(res["trust_level"], "trusted")
        # "Buxoro Amirligi" or "Temuriylar Sulolasi" must NOT be extracted as person names
        # So asks_names without real person names should note missing person names
        self.assertIn("aniq ism-familiya", res["verification_note"])

        # Cross-source year conflict detection on "qachon / nechanchi yil" query
        conflict_hits = [
            {
                "title": "Manba 1",
                "snippet": "Ushbu bino 1996-yilda qurib bitkazilgan.",
                "url": "https://uz.wikipedia.org/wiki/Bino",
                "domain": "uz.wikipedia.org",
            },
            {
                "title": "Manba 2",
                "snippet": "Mazkur inshoot 2001-yilda ochilgan.",
                "url": "https://kun.uz/news/123",
                "domain": "kun.uz",
            },
        ]
        res_conflict = pipeline_router.verify_and_reconcile_grounding_sources(
            "Ushbu bino nechanchi yilda qurilgan?",
            [],
            conflict_hits,
        )
        self.assertTrue(res_conflict["has_year_conflict"])
        self.assertIn("sanalar bo'yicha farq bor", res_conflict["verification_note"])

    def test_workspace_cue_word_boundaries_reject_uzbek_substrings(self):
        # False-positive Uzbek words containing "dom", "fon", "rang", "forma"
        self.assertFalse(pipeline_router.has_explicit_workspace_cue_words("Hurmatli domla, telefon raqamingizga qarang va islohot reforma haqida ayting"))
        # True workspace cue words
        self.assertTrue(pipeline_router.has_explicit_workspace_cue_words("Orqa fon va tugma rang hamda forma dizaynini o'zgartir"))
        self.assertTrue(pipeline_router.has_explicit_workspace_cue_words("DOM elementga modal qo'sh"))

    def test_project_dependency_graph_and_selective_context_neighbors(self):
        files = {
            "index.html": '<!DOCTYPE html><html><head><link rel="stylesheet" href="style.css"></head><body><script type="module" src="app.js"></script></body></html>',
            "style.css": "body { margin: 0; }",
            "app.js": 'import { formatPrice } from "./utils.js";\nconsole.log(formatPrice(100));',
            "utils.js": "export function formatPrice(n) { return '$' + n; }",
            "extra1.js": "export const a = 1;",
            "extra2.js": "export const b = 2;",
            "extra3.js": "export const c = 3;",
        }
        dep = workspace_context.build_project_dependency_graph(files)
        self.assertIn("utils.js", dep["imports"]["app.js"])
        self.assertIn("app.js", dep["imported_by"]["utils.js"])
        self.assertIn("app.js -> utils.js", dep["edges_summary"])

        ctx = workspace_context.build_selective_workspace_context(
            {"title": "Test Loyiha", "files": files},
            "app.js dagi narx chiqarishni tekshir",
            active_file="app.js",
        )
        self.assertIn("Bog'liqliklar:", ctx)
        # utils.js should be automatically pulled in as a full neighbor of app.js
        self.assertIn("```javascript:utils.js", ctx)
        self.assertIn("formatPrice", ctx)

    def test_verify_and_repair_applies_repaired_js_and_cleans_py_fences(self):
        files = {
            "index.html": '<!DOCTYPE html><html><body><div id="box"></div><script src="app.js"></script></body></html>',
            "app.js": '```javascript\nconst el = document.getElementById("box");\nif (el) { el.textContent = "Salom"; }\n```',
            "helper.py": "```python\ndef salom():\n    return 42\n```",
        }
        repaired, report = sql_engine.verify_and_repair_project_files(files)
        self.assertNotIn("```", repaired["app.js"])
        self.assertNotIn("```", repaired["helper.py"])
        self.assertTrue(any("Python AST sintaksis to'g'ri" in c for c in report["checks"]))

    def test_followup_deictic_pronoun_and_street_era_carryover(self):
        history = [
            {"role": "user", "content": "Toshkentdagi Amir Temur shoh ko'chasi tarixi haqida ma'lumot ber"},
            {"role": "assistant", "content": "Amir Temur shoh ko'chasi Toshkentning markaziy ko'chalaridan biri."},
        ]
        resolved_q, is_fup = web_search.resolve_contextual_search_query(
            "Bu ko'cha qayerda joylashgan va uzunligi qancha?",
            history,
        )
        self.assertTrue(is_fup)
        self.assertIn("Amir", resolved_q)
        self.assertIn("Temur", resolved_q)

        history_era = [
            {"role": "user", "content": "Buxoro amirligi va Mang'itlar sulolasi davri haqida aytib ber"},
            {"role": "assistant", "content": "Buxoro amirligi 1756-yilda tashkil topgan."},
        ]
        resolved_era, is_fup_era = web_search.resolve_contextual_search_query(
            "Uning oxirgi hukmdori kim bo'lgan?",
            history_era,
        )
        self.assertTrue(is_fup_era)
        self.assertIn("Buxoro", resolved_era)


if __name__ == "__main__":
    unittest.main()
