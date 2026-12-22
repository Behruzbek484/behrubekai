"""
Ob-havo provayderi uchun salbiy kontekst filtri (Negative Context Guard) va
sog'liq/oddiy suhbat xabarlarida ortiqcha qidiruvni to'xtatish bo'yicha unit-testlar.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline_router as pr
import web_search as ws


class TestWeatherNegativeContextGuard(unittest.TestCase):
    def test_ibuprofen_fever_drop_never_triggers_weather_or_web_search(self):
        q = "harorat ibuprofen ichganimdan so'ng pasaydi 37 darajaga tushdi"

        # 1. Ob-havo detektori qat'iy False qaytarishi shart
        self.assertTrue(ws.is_medical_or_body_temp_query(q))
        self.assertFalse(ws.is_weather_query(q))

        # 2. _fetch_open_meteo_weather to'g'ridan-to'g'ri chaqirilganda ham tarmoq so'rovi yuborilmasin
        with mock.patch.object(ws, "_http_get_text") as mocked_http:
            self.assertEqual(ws._fetch_open_meteo_weather(q), [])
            mocked_http.assert_not_called()

        # 3. live_web_search ichida ham ob-havo provayderi UMUMAN chaqirilmasin
        with mock.patch.object(ws, "_fetch_open_meteo_weather") as mocked_meteo, \
             mock.patch.object(ws, "_http_get_text", return_value=""), \
             mock.patch.object(ws, "is_web_search_circuit_open", return_value=False):
            ws.live_web_search(q, max_results=2, timeout=0.6)
            mocked_meteo.assert_not_called()

        # 4. Router buni oddiy suhbat (direct_llm) ga yo'naltiradi — tashqi web/RAG qidiruvi 0
        decision = pr.route_user_request(q, has_workspace=False, has_project=False)
        self.assertEqual(decision.mode, "simple_chat")
        self.assertEqual(decision.knowledge_lane, "direct_llm")
        self.assertFalse(decision.use_rag)
        should_web, reason = pr.should_trigger_live_web_search(
            q,
            rag_hits_count=0,
            route_mode=decision.mode,
            skip_rag_reason=decision.skip_rag_reason,
            knowledge_lane=decision.knowledge_lane,
        )
        self.assertFalse(should_web, f"Kutilmagan web qidiruv ishga tushdi: {reason}")
        self.assertFalse(pr.is_live_news_query(q))

    def test_health_improvement_and_medical_queries_block_weather_and_external_search(self):
        health_updates = [
            "ahvolim yaxshilandi, harorat 37 ga tushdi, tabletka ichdim",
            "paratsetamol ichdim, isitmam 39 dan 37.2 ga pasaydi",
            "tomog'im og'riyapti, haroratim 38 daraja issiq",
            "kasal bo'lib qoldim, harorat 40 daraja, sovuq qotyapman",
            "bugun ahvolim ancha yaxshi, dori ichganim yordam berdi",
            "kecha isitmam 38.5 edi, bugun 37 ga tushdi",
        ]
        for msg in health_updates:
            with self.subTest(msg=msg):
                self.assertFalse(ws.is_weather_query(msg), f"Ob-havo API noto'g'ri ishga tushdi: {msg!r}")
                self.assertFalse(pr.is_live_news_query(msg), f"live_news noto'g'ri ishga tushdi: {msg!r}")
                decision = pr.route_user_request(msg, has_workspace=False, has_project=False)
                self.assertEqual(decision.mode, "simple_chat")
                self.assertEqual(decision.knowledge_lane, "direct_llm")
                self.assertFalse(decision.use_rag)
                should_web, _ = pr.should_trigger_live_web_search(
                    msg,
                    rag_hits_count=0,
                    route_mode=decision.mode,
                    skip_rag_reason=decision.skip_rag_reason,
                    knowledge_lane=decision.knowledge_lane,
                )
                self.assertFalse(should_web)

    def test_non_weather_technical_and_science_queries_do_not_trigger_open_meteo(self):
        non_weather = [
            "suvning qaynash harorati necha daraja?",
            "protsessor harorati 85 daraja bo'lib ketdi",
            "Yomg'ir qanday hosil bo'ladi?",
        ]
        for msg in non_weather:
            with self.subTest(msg=msg):
                self.assertFalse(ws.is_weather_query(msg), f"Ob-havo bo'lmagan savol Open-Meteo ga tushdi: {msg!r}")
        # Ilmiy tushuntirish savoli live_news emas, general_rag bo'lib qolishi kerak
        self.assertFalse(pr.is_live_news_query("Yomg'ir qanday hosil bo'ladi?"))

    def test_real_weather_queries_still_trigger_open_meteo_and_live_news(self):
        real_weather = [
            "Toshkentda bugun ob-havo qanday?",
            "Samarqandda havo harorati necha daraja?",
            "Ertaga yomg'ir yog'adimi?",
            "Bugun qor yog'adimi?",
            "Ertaga havo qanday bo'ladi?",
            "Toshkentda havo issiqmi?",
            "Buxoroda bugun havo harorati 39 daraja bo'ladimi?",
            "Ташкент погода сегодня",
        ]
        for msg in real_weather:
            with self.subTest(msg=msg):
                self.assertTrue(ws.is_weather_query(msg), f"Haqiqiy ob-havo savoli o'tmadi: {msg!r}")
                decision = pr.route_user_request(msg, has_workspace=False, has_project=False)
                self.assertEqual(decision.knowledge_lane, "live_news", f"live_news bo'lmadi: {msg!r} -> {decision}")


if __name__ == "__main__":
    unittest.main()
