"""
Tizimli jonli yangiliklar, xalqaro RSS, sayt-cheklangan qidiruv va Evidence Gate
regressiya testlari (`web_search`, `search_orchestrator`, `pipeline_router`, `session_web_cache`).
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline_router as pr
import search_orchestrator as so
import session_web_cache as swc
import web_search as ws


class TestLiveNewsSystemicArchitecture(unittest.TestCase):
    def test_extract_and_strip_uzbek_inflected_news_sites(self) -> None:
        self.assertEqual(ws.extract_requested_news_sites("kun.uzdan qidirib ko'r"), ["kun.uz"])
        self.assertEqual(ws.extract_requested_news_sites("gazeta.uz dan bugungi xabarlarni ayt"), ["gazeta.uz"])
        self.assertEqual(ws.extract_requested_news_sites("bbc dan jahon yangiliklari"), ["bbc.com"])
        self.assertEqual(ws.extract_requested_news_sites("daryo.uzda bugun nima bo'ldi"), ["daryo.uz"])
        self.assertEqual(ws.extract_requested_news_sites("Amir Temur qachon tug'ilgan?"), [])

        stripped = ws.strip_requested_news_site_mentions("kun.uzdan qidirib ko'r")
        self.assertNotIn("uzdan", stripped.lower())
        self.assertNotIn("kun.uz", stripped.lower())

        cleaned_terms = ws._clean_search_query_terms("kun.uzdan qidirib ko'r")
        self.assertNotIn("uzdan", cleaned_terms.lower())

    def test_contextual_followup_site_resolution(self) -> None:
        broad_hist = [
            {"role": "user", "content": "dunyodagi bugungi yangiliklar haqida aytib ber yirik yangiliklar"},
            {"role": "assistant", "content": "Mana bugungi eng muhim yangiliklar."},
        ]
        resolved, did_resolve = ws.resolve_contextual_search_query("kun.uzdan qidirib ko'r", broad_hist)
        self.assertTrue(did_resolve)
        self.assertIn("kun.uz", resolved.lower())
        self.assertIn("yangilik", resolved.lower())
        self.assertNotIn("uzdan", resolved.lower())

        topic_hist = [
            {"role": "user", "content": "sun'iy intellekt bo'yicha so'nggi yangiliklar"},
            {"role": "assistant", "content": "Sun'iy intellekt bo'yicha yangiliklar."},
        ]
        resolved_t, did_resolve_t = ws.resolve_contextual_search_query("gazeta.uzdan qidirib ko'r", topic_hist)
        self.assertTrue(did_resolve_t)
        self.assertIn("gazeta.uz", resolved_t.lower())
        self.assertIn("intellekt", resolved_t.lower())

    def test_explicit_news_vs_encyclopedia_classification(self) -> None:
        self.assertTrue(ws.is_explicit_news_search_query("dunyodagi bugungi yangiliklar haqida aytib ber yirik yangiliklar"))
        self.assertTrue(ws.is_explicit_news_search_query("kun.uzdan qidirib ko'r"))
        self.assertTrue(ws.is_explicit_news_search_query("sun'iy intellekt bo'yicha so'nggi yangiliklar"))
        self.assertTrue(ws.is_explicit_news_search_query("bitcoin narxi bugun qancha"))
        self.assertTrue(ws.is_explicit_news_search_query("bugungi eng yirik texnologiya yangiliklari"))

        self.assertFalse(ws.is_explicit_news_search_query("Anqara jangi 1402 qanday bo'lgan"))
        self.assertFalse(ws.is_explicit_news_search_query("Amir Temur kim bo'lgan"))
        self.assertFalse(ws.is_explicit_news_search_query("Python asyncio qanday ishlaydi"))

    def test_google_news_publisher_domain_preserved(self) -> None:
        gnews_url = "https://news.google.com/rss/articles/CBMiWmh0dHBzOi8vd3d3LmJiYy5jb20vbmV3cy93b3JsZC0xMjM0NTY"
        self.assertEqual(so.normalize_source_domain(gnews_url, "bbc.com"), "bbc.com")
        self.assertEqual(so.normalize_source_domain(gnews_url, "kun.uz"), "kun.uz")
        self.assertEqual(so.normalize_source_domain(gnews_url, "theguardian.com"), "theguardian.com")
        self.assertEqual(so.classify_trust_tier("bbc.com", "google_news_rss"), "trusted")
        self.assertEqual(so.classify_trust_tier("kun.uz", "google_news_rss"), "trusted")

    def test_evidence_gate_rejects_undated_wiki_and_handles_cyrillic_stopwords(self) -> None:
        now_ts = time.time()
        wiki_hit = so.SearchHit(
            title="Hindistondagi ommaviy axborot vositalari",
            url="https://uz.wikipedia.org/wiki/Hindistondagi_ommaviy_axborot_vositalari",
            snippet="Hindistondagi ommaviy axborot vositalari bir necha turlardan iborat.",
            source="uz.wikipedia.org",
            trust_tier="trusted",
            provider="uz_wiki",
            published_at="",
            pub_ts=0.0,
        )
        news_hit_1 = so.SearchHit(
            title="Israel says it targeted Hamas military chief in overnight Gaza strike",
            url="https://www.bbc.co.uk/news/articles/example-1",
            snippet="(06.12.2026, BBC) Israel says it targeted Hamas military chief in overnight Gaza strike.",
            source="bbc.co.uk",
            trust_tier="trusted",
            provider="world_rss",
            published_at="06.12.2026",
            pub_ts=now_ts - 3600,
        )
        news_hit_2 = so.SearchHit(
            title="Polls close in Gambia presidential election",
            url="https://www.theguardian.com/world/2026/dec/06/gambia-polls",
            snippet="(06.12.2026, The Guardian) Polls close in Gambia presidential election.",
            source="theguardian.com",
            trust_tier="trusted",
            provider="world_rss",
            published_at="06.12.2026",
            pub_ts=now_ts - 7200,
        )
        kept, rejected, ok, reason = so.evaluate_evidence_sufficiency(
            "dunyodagi bugungi yangiliklar haqida aytib ber yirik yangiliklar",
            [wiki_hit, news_hit_1, news_hit_2],
            knowledge_lane="live_news",
        )
        self.assertTrue(ok, msg=f"Expected sufficient news evidence, got {reason}")
        kept_sources = {h.source for h in kept}
        self.assertNotIn("uz.wikipedia.org", kept_sources)
        self.assertIn("bbc.co.uk", kept_sources)
        self.assertIn("theguardian.com", kept_sources)
        self.assertTrue(any(r["reason"] == "undated_encyclopedia_for_live_news" for r in rejected))

    def test_admin_dissertation_notice_filtered_from_news(self) -> None:
        thesis_title = "Yusupova Dilnoza ning falsafa doktori (PhD) dissertatsiyasi himoyasi e'loni"
        normal_title = "O'zbekistonda yangi energetika loyihasi ishga tushirildi"
        self.assertTrue(bool(ws._NON_NEWS_ADMIN_NOTICE_RE.search(thesis_title)))
        self.assertFalse(bool(ws._NON_NEWS_ADMIN_NOTICE_RE.search(normal_title)))

    def test_router_routes_live_news_and_crypto_but_blocks_medical_guard(self) -> None:
        for q in (
            "dunyodagi bugungi yangiliklar haqida aytib ber yirik yangiliklar",
            "kun.uzdan qidirib ko'r",
            "gazeta.uz dan bugungi xabarlarni ayt",
            "bitcoin narxi bugun qancha",
            "bugungi eng yirik texnologiya yangiliklari",
        ):
            rd = pr.route_user_request(q)
            self.assertEqual(rd.knowledge_lane, "live_news", msg=f"Query failed to route to live_news: {q!r}")

        # Tibbiy / tana harorati salbiy himoyasi buzilmasligi shart
        rd_med = pr.route_user_request("harorat ibuprofen ichganimdan so'ng pasaydi 37 darajaga tushdi")
        self.assertEqual(rd_med.knowledge_lane, "direct_llm")

    def test_live_web_search_never_calls_wikipedia_for_world_news_or_site_query(self) -> None:
        now_ts = time.time()
        fake_world_hits = [
            {
                "title": "Major global climate accord signed in Geneva",
                "snippet": "(06.12.2026, BBC) Leaders signed a new climate agreement in Geneva.",
                "url": "https://www.bbc.co.uk/news/world-2026-1",
                "source": "bbc.co.uk",
                "pub_date": "06.12.2026",
                "pub_ts": now_ts - 1800,
                "provider": "world_rss",
            },
            {
                "title": "Global markets rally on inflation report",
                "snippet": "(06.12.2026, The Guardian) Stock indexes rose sharply after new data.",
                "url": "https://www.theguardian.com/world/2026/dec/06/markets",
                "source": "theguardian.com",
                "pub_date": "06.12.2026",
                "pub_ts": now_ts - 3600,
                "provider": "world_rss",
            },
        ]
        fake_kun_hits = [
            {
                "title": "Yangi O'zbekiston byudjet loyihasi hafta dayjesti",
                "snippet": "(06.12.2026, kun.uz) Byudjet loyihasi parlamentda muhokama qilindi.",
                "url": "https://kun.uz/news/2026/12/06/byudjet",
                "source": "kun.uz",
                "pub_date": "06.12.2026",
                "pub_ts": now_ts - 1200,
                "provider": "site_rss",
            },
        ]

        with patch.object(ws, "_search_wikipedia_api", side_effect=AssertionError("Wikipedia must not be called for live news")) as mock_wiki, \
             patch.object(ws, "_search_world_news_rss", return_value=fake_world_hits), \
             patch.object(ws, "_search_google_news_rss", return_value=[]):
            res_world = ws.live_web_search(
                "dunyodagi bugungi yangiliklar haqida aytib ber yirik yangiliklar",
                max_results=4,
            )
            self.assertEqual(mock_wiki.call_count, 0)
            self.assertTrue(res_world["ok"])
            self.assertGreaterEqual(len(res_world["results"]), 2)
            self.assertTrue(all("wikipedia" not in r["source"] for r in res_world["results"]))

        with patch.object(ws, "_search_wikipedia_api", side_effect=AssertionError("Wikipedia must not be called for site news")) as mock_wiki2, \
             patch.object(ws, "_search_requested_site_news", return_value=fake_kun_hits), \
             patch.object(ws, "_search_google_news_rss", return_value=[]):
            res_site = ws.live_web_search("kun.uzdan qidirib ko'r", max_results=4)
            self.assertEqual(mock_wiki2.call_count, 0)
            self.assertTrue(res_site["ok"])
            self.assertEqual(res_site["results"][0]["source"], "kun.uz")

    def test_pack_hits_preserves_pub_date_and_respects_budget(self) -> None:
        hits = [
            {
                "title": "Geneva climate accord signed by 40 nations",
                "snippet": "Ministers approved binding emissions targets at the United Nations summit in Geneva.",
                "source": "bbc.co.uk",
                "pub_date": "06.12.2026",
                "url": "https://bbc.co.uk/news/climate-1",
            },
            {
                "title": "European central banks cut benchmark rates",
                "snippet": "Financial markets surged in Frankfurt and London following the quarter-point rate cut.",
                "source": "theguardian.com",
                "pub_date": "06.12.2026",
                "url": "https://theguardian.com/business/rates-2",
            },
            {
                "title": "Tashkent metro opens three new elevated stations",
                "snippet": "Transport officials announced expanded daily commuter service across eastern districts.",
                "source": "kun.uz",
                "pub_date": "06.12.2026",
                "url": "https://kun.uz/news/metro-3",
            },
            {
                "title": "NASA spacecraft completes lunar south pole flyby",
                "snippet": "Telemetry confirmed high-resolution ice crater imagery transmitted back to Houston.",
                "source": "reuters.com",
                "pub_date": "06.12.2026",
                "url": "https://reuters.com/science/lunar-4",
            },
        ]
        packed = swc.pack_hits_to_token_budget("dunyodagi bugungi yangiliklar", hits, max_tokens=500)
        self.assertIn("[1 | 06.12.2026 | bbc.co.uk]", packed)
        self.assertIn("[2 | 06.12.2026 | theguardian.com]", packed)
        self.assertIn("[3 | 06.12.2026 | kun.uz]", packed)
        self.assertLessEqual(swc.estimate_uzbek_tokens(packed), 500)

    def test_uzbek_rss_latin_normalization(self) -> None:
        raw = "«Yangi Özbekiston» partiyasi: Toşkentda yirik ğalaba va futbolçilarga taʼsir körsatdi"
        norm = ws.normalize_uzbek_rss_text(raw)
        self.assertIn("O'zbekiston", norm)
        self.assertIn("Toshkentda", norm)
        self.assertIn("g'alaba", norm)
        self.assertIn("futbolchilarga", norm)
        self.assertIn("ko'rsatdi", norm)
        self.assertNotIn("ö", norm)
        self.assertNotIn("ş", norm)
        self.assertNotIn("ğ", norm)
        self.assertNotIn("ç", norm)

    def test_crypto_price_query_and_coingecko_official_api(self) -> None:
        self.assertTrue(ws.is_crypto_price_query("bitcoin narxi bugun qancha"))
        self.assertTrue(ws.is_crypto_price_query("ethereum kursi hozir qancha"))
        self.assertTrue(ws.is_crypto_price_query("solana va toncoin narxi"))
        self.assertFalse(ws.is_crypto_price_query("bitcoin qanday ishlaydi"))
        self.assertFalse(ws.is_crypto_price_query("blokcheyn nima degani"))

        fake_json = '{"bitcoin": {"usd": 43965, "usd_24h_change": -1.2}}'
        ws._CRYPTO_PRICE_CACHE.clear()
        with patch.object(ws, "_http_get_text", return_value=fake_json):
            hits = ws._fetch_coingecko_crypto_prices("bitcoin narxi bugun qancha")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["source"], "api.coingecko.com")
            self.assertIn("$43,965.00 USD", hits[0]["snippet"])
            self.assertIn("-1.20%", hits[0]["snippet"])
            self.assertEqual(so.classify_trust_tier("api.coingecko.com", "coingecko_api"), "official_api")

    def test_dynamic_system_prompt_date_refresh(self) -> None:
        from datetime import datetime, timedelta, timezone

        dt_dec6 = datetime(2026, 12, 6, 12, 0, tzinfo=timezone(timedelta(hours=5)))
        stale_saved = "Sen yordamchisan.\nBugun 2026-yil 3-dekabr. Faktlarga tayan."
        refreshed = pr.resolve_system_prompt_placeholders(stale_saved, now_dt=dt_dec6)
        self.assertIn("Bugun 2026-yil 6-dekabr.", refreshed)
        self.assertNotIn("Bugun 2026-yil 3-dekabr.", refreshed)
        self.assertNotIn("Bugun ", pr.STATIC_LAYER1_SYSTEM_PROMPT)
        self.assertIn(pr.format_tashkent_date_label(dt_dec6), pr.format_tashkent_time_prefix(dt_dec6))

    def test_aborted_corrupted_history_hygiene(self) -> None:
        dirty_hist = [
            {"role": "user", "content": "salom"},
            {"role": "assistant", "content": "Salom! Qanday yordam bera olaman?"},
            {"role": "user", "content": "istanbulning asl nomi islombo'l bo'lganmi"},
            {
                "role": "assistant",
                "content": (
                    "The user is asking about whether Istanbul's original name was Islamopol.\n"
                    "According to rule 1 - Aniqlik: do not fabricate.\n"
                    "Let me provide a clear answer.\n</"
                ),
            },
            {"role": "user", "content": "kun.uzdan qidirib ko'r"},
            {"role": "assistant", "content": "*(Javob to'xtatildi)*"},
        ]
        cleaned = pr.sanitize_history_messages_for_model(dirty_hist)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0]["content"], "salom")
        self.assertEqual(cleaned[1]["content"], "Salom! Qanday yordam bera olaman?")

    def test_standard_mode_live_news_skips_heavy_thinking_for_speed(self) -> None:
        import app as app_mod

        _, eff_live_std = app_mod.resolve_effective_thinking(
            think_mode="on",
            legacy_thinking_mode=True,
            default_think_mode="auto",
            route_mode="knowledge_rag",
            query="dunyodagi bugungi yangiliklar haqida aytib ber yirik yangiliklar",
            chat_run_mode="standard",
            knowledge_lane="live_news",
        )
        self.assertFalse(eff_live_std, "Standard mode live_news must skip heavy <think> for fast response")

        # Explicit Think tab still enables thinking
        _, eff_live_think = app_mod.resolve_effective_thinking(
            think_mode="on",
            legacy_thinking_mode=True,
            default_think_mode="auto",
            route_mode="knowledge_rag",
            query="dunyodagi bugungi yangiliklar haqida batafsil tahlil",
            chat_run_mode="think",
            knowledge_lane="live_news",
        )
        self.assertTrue(eff_live_think)


if __name__ == "__main__":
    unittest.main()
