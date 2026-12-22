"""Unit tests for unified SearchProvider adapters and SearchStrategy selection."""

import json
import os
import sys
import unittest
from unittest import mock

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import search_providers as sp
import web_search as ws


def _fake_normalize(raw_items, *, max_results=4):
    return [
        {"title": t, "url": u, "snippet": s, "source": "example.com", "domain": "example.com"}
        for u, t, s in raw_items
        if str(u).startswith("https://")
    ][:max_results]


class TestJsonApiSearchAdapters(unittest.TestCase):
    def test_adapter_names_and_priority_order(self):
        self.assertEqual(
            [a.name for a in sp.GENERAL_API_ADAPTERS],
            ["google_cse", "brave", "tavily", "serper"],
        )
        env = {
            "SERPER_API_KEY": "k-serper",
            "BRAVE_SEARCH_API_KEY": "k-brave",
            "GOOGLE_CSE_API_KEY": "only-key-without-cx",
        }
        self.assertEqual(sp.get_configured_adapter_names(env=env), ("brave", "serper"))
        env_full = {**env, "GOOGLE_CSE_CX": "cx-123"}
        self.assertEqual(sp.get_configured_adapter_names(env=env_full), ("google_cse", "brave", "serper"))

    def test_each_provider_builds_expected_request_and_extracts_items(self):
        cases = [
            (
                "google_cse",
                {"GOOGLE_CSE_API_KEY": "g-key", "GOOGLE_CSE_CX": "g-cx"},
                "GET",
                {"items": [{"link": "https://example.com/g", "title": "G", "snippet": "GS"}]},
                "g-key",
            ),
            (
                "brave",
                {"BRAVE_SEARCH_API_KEY": "b-secret"},
                "GET",
                {"web": {"results": [{"url": "https://example.com/b", "title": "B", "description": "BS"}]}},
                "b-secret",
            ),
            (
                "tavily",
                {"TAVILY_API_KEY": "t-secret"},
                "POST",
                {"results": [{"url": "https://example.com/t", "title": "T", "content": "TS"}]},
                "t-secret",
            ),
            (
                "serper",
                {"SERPER_API_KEY": "s-secret"},
                "POST",
                {"organic": [{"link": "https://example.com/s", "title": "S", "snippet": "SS"}]},
                "s-secret",
            ),
        ]
        for name, env, expected_method, payload, secret in cases:
            with self.subTest(provider=name):
                captured = {}

                def _req(url, method="GET", body_bytes=None, timeout=3.0, max_bytes=200_000, extra_headers=None):
                    captured["url"] = url
                    captured["method"] = method
                    captured["body_bytes"] = body_bytes
                    captured["headers"] = extra_headers or {}
                    return json.dumps(payload)

                hits = sp.EXTERNAL_ADAPTER_BY_NAME[name].search(
                    "O'zbekiston",
                    max_results=3,
                    timeout=2.0,
                    request_fn=_req,
                    normalize_fn=_fake_normalize,
                    env=env,
                )
                self.assertEqual(captured["method"], expected_method)
                self.assertEqual(len(hits), 1)
                self.assertTrue(hits[0]["url"].startswith("https://example.com/"))
                self.assertNotIn(secret, json.dumps(hits))

    def test_run_configured_adapters_stops_at_first_non_empty(self):
        calls = []

        def _req(url, **_kwargs):
            calls.append(url)
            if "brave" in url:
                return json.dumps({"web": {"results": [{"url": "https://example.com/ok", "title": "OK", "description": "D"}]}})
            return json.dumps({})

        env = {"BRAVE_SEARCH_API_KEY": "b-k", "TAVILY_API_KEY": "t-k"}
        hits = sp.run_configured_adapters(
            "test",
            max_results=2,
            timeout=1.5,
            request_fn=_req,
            normalize_fn=_fake_normalize,
            env=env,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["url"], "https://example.com/ok")

    def test_adapter_handles_bad_json_and_empty_query(self):
        adapter = sp.EXTERNAL_ADAPTER_BY_NAME["brave"]
        self.assertEqual(
            adapter.search(
                "   ",
                request_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not call")),
                normalize_fn=_fake_normalize,
                env={"BRAVE_SEARCH_API_KEY": "k"},
            ),
            [],
        )
        self.assertEqual(
            adapter.search(
                "hello",
                request_fn=lambda *a, **k: "{not-json",
                normalize_fn=_fake_normalize,
                env={"BRAVE_SEARCH_API_KEY": "k"},
            ),
            [],
        )

    def test_web_search_wrappers_preserve_http_request_mocking(self):
        fake_json = json.dumps({
            "results": [
                {"url": "https://docs.python.org/3/", "title": "Python Docs", "content": "Official docs"},
                {"url": "http://127.0.0.1/secret", "title": "Local", "content": "Blocked"},
            ]
        })
        clean_env = {"TAVILY_API_KEY": "tvly-test-key"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(ws.get_configured_general_search_providers(), ("tavily",))
            with mock.patch.object(ws, "_http_request_text", return_value=fake_json):
                hits = ws._search_tavily_web("python asyncio", max_results=3, timeout=1.5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["url"], "https://docs.python.org/3/")


class TestSearchStrategies(unittest.TestCase):
    def _ctx(self, **overrides):
        base = dict(
            clean_q="test query",
            max_results=4,
            rem=3.0,
            is_currency_q=False,
            is_weather_q=False,
            is_crypto_q=False,
            is_cyrillic_q=False,
            requested_sites=(),
            is_explicit_news_q=False,
            is_global_topic=False,
            use_uz_news_filter=False,
            has_configured_apis=False,
        )
        base.update(overrides)
        return sp.SearchStrategyContext(**base)

    def test_strategy_selection_order(self):
        self.assertEqual(sp.select_search_strategy(self._ctx(is_currency_q=True, is_explicit_news_q=True), ws.SEARCH_STRATEGIES).name, "structured_realtime")
        self.assertEqual(sp.select_search_strategy(self._ctx(requested_sites=("kun.uz",), is_explicit_news_q=True), ws.SEARCH_STRATEGIES).name, "requested_site_news")
        self.assertEqual(sp.select_search_strategy(self._ctx(is_explicit_news_q=True), ws.SEARCH_STRATEGIES).name, "explicit_news")
        self.assertEqual(sp.select_search_strategy(self._ctx(use_uz_news_filter=True), ws.SEARCH_STRATEGIES).name, "uz_news_or_law")
        self.assertEqual(sp.select_search_strategy(self._ctx(is_global_topic=True), ws.SEARCH_STRATEGIES).name, "global_topic")
        self.assertEqual(sp.select_search_strategy(self._ctx(), ws.SEARCH_STRATEGIES).name, "general_encyclopedia")

    def test_wave1_tasks_are_uniform_search_tasks(self):
        strat = sp.select_search_strategy(self._ctx(is_weather_q=True), ws.SEARCH_STRATEGIES)
        tasks, cap = strat.build_wave1(self._ctx(is_weather_q=True, clean_q="Toshkent ob-havo"))
        self.assertGreaterEqual(cap, 1.0)
        self.assertTrue(all(isinstance(t, sp.SearchTask) for t in tasks))
        self.assertIn("open_meteo", [t.provider for t in tasks])

    def test_general_wave2_skips_when_hits_present_without_fresh_intent(self):
        strat = sp.select_search_strategy(self._ctx(), ws.SEARCH_STRATEGIES)
        self.assertEqual(
            strat.build_wave2(self._ctx(clean_q="Amir Temur"), [{"source": "uz.wikipedia.org"}], 1.5),
            [],
        )


class TestCleanSnippetTrimming(unittest.TestCase):
    def test_trim_never_cuts_mid_year_and_prefers_sentence_end(self):
        text = (
            "Javohir Sindarov 2005-yil 8-dekabrda tug'ilgan. "
            "U 2025-yilgi Jahon kubogi finalida g'alaba qozondi. "
            "2026-yilgi Nomzodlar turnirida g'oliblikni qo'lga kiritdi."
        )
        trimmed = ws._trim_to_clean_boundary(text, 108)
        self.assertFalse(trimmed.endswith("202..."))
        self.assertTrue(trimmed.endswith("qozondi."))

    def test_format_web_context_preserves_full_wiki_intro_and_dedups_rss_title(self):
        long_intro = (
            "Javohir Sindarov (Sindarov Javohir; 2005-yil 8-dekabr, Toshkent, Oʻzbekiston) — shaxmat boʻyicha "
            "19-jahon chempioni. Shaxmat bo‘yicha O‘zbekiston chempionatining bronza medali sovrindori (2018-yil). "
            "Oʻzbekiston chempioni (2019-yil). Hindistonning Chennay shahrida oʻtkazilgan 44-shaxmat Olimpiadasi "
            "gʻolibi. Oʻzbekistonda xizmat koʻrsatgan sportchi unvoni, Oʻzbekiston iftixori faxriy unvoni va "
            "Mehnat shuhrati , Fidokorona xizmatlari uchun , Buyuk xizmatlari uchun ordeni sohibi. "
            "U Shaxmat boʻyicha 2025-yilgi Jahon kubogi finalida Wei Yi ustidan gʻalaba qozondi va 2026-yilgi "
            "Nomzodlar turniriga yoʻllanma oldi. 2026-yilgi Nomzodlar turnirida gʻoliblikni qoʻlga kiritdi. "
            "Javohir 2026-yil 10-dekabr kuni amaldagi chempion Gukesh Dommarajuni magʻlub etib, shaxmat boʻyicha "
            "jahon chempioni unvonini qoʻlga kiritdi."
        )
        rss_title = "Синдаров — Карлсен: The Guardian предложила шахматный матч"
        block = ws.format_web_context_block([
            {
                "title": "Javohir Sindarov",
                "source": "uz.wikipedia.org",
                "url": "https://uz.wikipedia.org/wiki/Javohir_Sindarov",
                "snippet": ws._extract_wiki_intro_paragraphs(long_intro, max_paragraphs=3, max_chars=880),
            },
            {
                "title": rss_title,
                "source": "uz.kursiv.media",
                "url": "https://uz.kursiv.media/test",
                "snippet": f"(14.12.2026, Kursiv Media Узбекистан) {rss_title}",
            },
        ])
        self.assertIn("2026-yil 10-dekabr kuni amaldagi chempion Gukesh Dommarajuni", block)
        self.assertNotIn("202...", block)
        self.assertEqual(block.count(rss_title), 1)
        self.assertLessEqual(len(block), ws.MAX_WEB_CONTEXT_CHARS)

    def test_pack_hits_omits_bare_year_section_and_dedups_rss_title(self):
        import session_web_cache as swc

        rss_title = "Синдаров второй раз подряд обыграл Гукеша в матче за шахматную корону"
        packed = swc.pack_hits_to_token_budget(
            "javohir sindarov kimni yutdi",
            [
                {
                    "title": "Javokhir Sindarov",
                    "source": "en.wikipedia.org",
                    "section": "2024",
                    "snippet": "Javokhir Sindarov is an Uzbek chess grandmaster and the reigning World Chess Champion.",
                },
                {
                    "title": rss_title,
                    "source": "news.sportbox.ru",
                    "pub_date": "30.11.2026",
                    "snippet": f"(30.11.2026, Sportbox) {rss_title}",
                },
            ],
            max_tokens=900,
        )
        self.assertNotIn("/ 2024", packed)
        self.assertEqual(packed.count(rss_title), 1)

    def test_pack_hits_prioritizes_uz_wiki_and_skips_noisy_table_when_not_stats(self):
        import session_web_cache as swc

        noisy_table = (
            "[Jadval (World Championship 2026): Rating | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14] "
            "Javokhir Sindarov | 2782 | 0.5 | 0.5 | 0.5 | 0.5 | 1 | 1 | 0.5 | 0.5 | 0.5 | 0.5 | 0 | 1 | 0.5 | 7.5; "
            "Gukesh Dommaraju | 2710 | 0.5 | 0.5 | 0.5 | 0.5 | 0 | 0 | 0.5 | 0.5 | 0.5 | 0.5 | 1 | 0 | 0.5 | 5.5"
        )
        hits = [
            {
                "title": "Javokhir Sindarov",
                "source": "en.wikipedia.org",
                "snippet": "Javokhir Sindarov is an Uzbek chess grandmaster and reigning World Chess Champion.",
                "table_snippet": noisy_table,
            },
            {
                "title": "Javohir Sindarov",
                "source": "uz.wikipedia.org",
                "snippet": "Javohir 2026-yil 10-dekabr kuni Gukesh Dommarajuni mag'lub etib jahon chempioni bo'ldi.",
            },
        ]
        packed_bio = swc.pack_hits_to_token_budget("javohir sindarov kimni yutdi", hits, max_tokens=900)
        self.assertLess(packed_bio.index("uz.wikipedia.org"), packed_bio.index("en.wikipedia.org"))
        self.assertNotIn("[Jadval]", packed_bio)

        packed_tbl = swc.pack_hits_to_token_budget("javohir sindarov reyting va jadval hisobi", hits, max_tokens=900)
        self.assertIn("[Jadval]", packed_tbl)


if __name__ == "__main__":
    unittest.main()
