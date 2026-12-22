import asyncio
import json
import os
import sys
import unittest
from types import SimpleNamespace

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app as app_mod
import search_orchestrator as so


def _collect_sse_events(body_iterator):
    async def _drain():
        out = []
        async for chunk in body_iterator:
            text = chunk.decode("utf-8", errors="ignore") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
            for line in text.splitlines():
                if line.startswith("data: "):
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        continue
                    try:
                        out.append(json.loads(payload))
                    except Exception:
                        pass
        return out

    return asyncio.run(_drain())


class TestSearchOrchestrator(unittest.TestCase):
    def test_01_canonicalize_url_and_normalize_source_domain(self):
        u1 = so.canonicalize_url("https://www.Kun.uz/news/2026/metro/?utm_source=tg&fbclid=123&id=7")
        u2 = so.canonicalize_url("https://kun.uz/news/2026/metro?id=7")
        self.assertEqual(u1, u2)
        self.assertEqual(u1, "https://kun.uz/news/2026/metro?id=7")

        self.assertEqual(so.normalize_source_domain("", "wikipedia-uz"), "uz.wikipedia.org")
        self.assertEqual(so.normalize_source_domain("", "wikipedia-en"), "en.wikipedia.org")
        self.assertEqual(so.normalize_source_domain("https://www.reuters.com/world/a", ""), "reuters.com")

        self.assertEqual(so.classify_trust_tier("cbu.uz"), "official_api")
        self.assertEqual(so.classify_trust_tier("en.wikipedia.org"), "trusted")
        self.assertEqual(so.classify_trust_tier("random-blog.example"), "web")
        self.assertEqual(so.classify_trust_tier("local", provider="offline_rag"), "offline_rag")

    def test_02_evidence_sufficiency_gate_rejects_texas_and_britannica_keeps_ankara(self):
        query = "1402-yilgi Anqara jangida Amir Temur va Usmonli sultoni Boyazid Yildirim o'rtasidagi jang"
        hits = [
            so.SearchHit(
                title="Texas",
                snippet="Texas is a state in the South Central region of the United States.",
                url="https://en.wikipedia.org/wiki/Texas",
                source="en.wikipedia.org",
                trust_tier="trusted",
            ),
            so.SearchHit(
                title="Encyclopædia Britannica",
                snippet="Encyclopædia Britannica is a general knowledge English-language encyclopaedia.",
                url="https://en.wikipedia.org/wiki/Encyclop%C3%A6dia_Britannica",
                source="en.wikipedia.org",
                trust_tier="trusted",
            ),
            so.SearchHit(
                title="Battle of Ankara",
                snippet="The Battle of Ankara was fought on 20 July 1402 between Timur and Ottoman Sultan Bayezid I.",
                url="https://en.wikipedia.org/wiki/Battle_of_Ankara",
                source="en.wikipedia.org",
                trust_tier="trusted",
            ),
        ]
        kept, rejected, ok, reason = so.evaluate_evidence_sufficiency(query, hits, knowledge_lane="general_rag")
        self.assertTrue(ok)
        self.assertEqual(reason, "sufficient")
        self.assertEqual([h.title for h in kept], ["Battle of Ankara"])
        rejected_titles = {r["title"]: r["reason"] for r in rejected}
        self.assertEqual(rejected_titles.get("Texas"), "off_topic_zero_entity_match")
        self.assertEqual(rejected_titles.get("Encyclopædia Britannica"), "generic_meta_page")

    def test_03_evidence_sufficiency_gate_passes_official_api_broad_news_and_bilingual_hits(self):
        # 1) Official API (CBU) passes unconditionally
        cbu_hit = so.SearchHit(
            title="Markaziy bank rasmiy valyuta kursi",
            snippet="1 USD = 12 850 UZS",
            url="https://cbu.uz/oz/arkhiv-kursov-valyut/json/",
            source="cbu.uz",
            trust_tier="official_api",
        )
        kept_api, rej_api, ok_api, _ = so.evaluate_evidence_sufficiency(
            "bugun dollar qancha", [cbu_hit], knowledge_lane="live_news"
        )
        self.assertTrue(ok_api)
        self.assertEqual(len(kept_api), 1)
        self.assertEqual(len(rej_api), 0)

        # 2) Broad Uzbekistan news query with Uzbek inflections passes trusted RSS
        news_hit = so.SearchHit(
            title="Toshkentda yangi metro liniyasi ochildi",
            snippet="[03.12.2026] Yangi bekatlar foydalanishga topshirildi.",
            url="https://kun.uz/news/2026/12/03/metro",
            source="kun.uz",
            trust_tier="trusted",
        )
        kept_news, _, ok_news, _ = so.evaluate_evidence_sufficiency(
            "O'zbekistonda so'nggi kunlardagi eng muhim yangiliklar nimalar? Qisqacha manbalari bilan aytib ber.",
            [news_hit],
            knowledge_lane="live_news",
        )
        self.assertTrue(ok_news)
        self.assertEqual(len(kept_news), 1)

        # 3) Bilingual entity match: Quddus + Umar ibn al Hattob <-> Jerusalem + Umar
        jer_hit = so.SearchHit(
            title="Siege of Jerusalem (636–637)",
            snippet="Jerusalem surrendered to Caliph Umar ibn al-Khattab in 637.",
            url="https://en.wikipedia.org/wiki/Siege_of_Jerusalem_(636%E2%80%93637)",
            source="en.wikipedia.org",
            trust_tier="trusted",
        )
        kept_bi, _, ok_bi, _ = so.evaluate_evidence_sufficiency(
            "Quddusni birinchi bo'lib Umar ibn al Hattob fath qilganmi?",
            [jer_hit],
            knowledge_lane="general_rag",
        )
        self.assertTrue(ok_bi)
        self.assertEqual(len(kept_bi), 1)

        # 4) Social noise with 0 entity overlap is rejected
        social_hit = so.SearchHit(
            title="Random Viral Post",
            snippet="Watch this funny cat video today.",
            url="https://www.tiktok.com/@cats/video/123",
            source="tiktok.com",
            trust_tier="web",
        )
        kept_soc, rej_soc, ok_soc, _ = so.evaluate_evidence_sufficiency(
            "Alisher Navoiy Xamsa asari",
            [social_hit],
            knowledge_lane="general_rag",
        )
        self.assertFalse(ok_soc)
        self.assertEqual(len(kept_soc), 0)
        self.assertEqual(rej_soc[0]["reason"], "social_noise")

    def test_04_dedupe_and_rank_merges_tracking_urls_and_preserves_rich_fields(self):
        hits = [
            so.SearchHit(
                title="Battle of Ankara",
                snippet="Short snippet.",
                url="https://www.en.wikipedia.org/wiki/Battle_of_Ankara?utm_source=ddg",
                source="en.wikipedia.org",
                trust_tier="trusted",
                relevance_score=0.6,
            ),
            so.SearchHit(
                title="Battle of Ankara",
                snippet="Much longer detailed snippet about Timur and Bayezid I in 1402.",
                url="https://en.wikipedia.org/wiki/Battle_of_Ankara",
                source="en.wikipedia.org",
                trust_tier="trusted",
                relevance_score=0.85,
                table_snippet="| Winner | Timurid Empire |",
            ),
            so.SearchHit(
                title="Random Blog on Ankara",
                snippet="Blog post about Ankara 1402.",
                url="https://history-blog.example/ankara",
                source="history-blog.example",
                trust_tier="web",
                relevance_score=0.75,
            ),
        ]
        ranked = so.dedupe_and_rank_hits(hits, max_results=4)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0].source, "en.wikipedia.org")
        self.assertIn("Much longer detailed snippet", ranked[0].snippet)
        self.assertIn("Timurid Empire", ranked[0].table_snippet)

    def test_05_orchestrator_ephemeral_enrichment_extra_providers_and_cancellation(self):
        eph_calls = []

        def fake_live(q, max_results=4, timeout=3.0):
            return {"ok": True, "results": [], "web_context": "", "warning": ""}

        def fake_ephemeral(q, max_results=3, timeout_sec=2.0):
            eph_calls.append(q)
            return {
                "ok": True,
                "results": [
                    {
                        "title": "Abdul Hamid II",
                        "url": "https://en.wikipedia.org/wiki/Abdul_Hamid_II",
                        "snippet": "Abdul Hamid II was called the Red Sultan (Qizil Sulton) by critics.",
                        "source": "en.wikipedia.org",
                    }
                ],
            }

        def failing_provider(q, max_results=4, timeout=3.0):
            raise RuntimeError("simulated provider outage")

        def wikidata_provider(q, max_results=4, timeout=3.0):
            return [
                {
                    "title": "Abdul Hamid II (Q134817)",
                    "url": "https://www.wikidata.org/wiki/Q134817",
                    "snippet": "Ottoman sultan (1876–1909), nickname Red Sultan.",
                    "source": "wikidata.org",
                }
            ]

        orch = so.SearchOrchestrator(
            live_web_fn=fake_live,
            ephemeral_enrich_fn=fake_ephemeral,
            extra_providers=[("broken_ext", failing_provider), ("wikidata", wikidata_provider)],
        )

        # Fast mode (allow_ephemeral_enrich=False) skips ephemeral, still merges extra provider safely
        res_fast = orch.search(
            "Usmoniylar imperiyasida qizil sulton kim edi?",
            knowledge_lane="general_rag",
            allow_ephemeral_enrich=False,
        )
        self.assertTrue(res_fast.ok)
        self.assertEqual(len(eph_calls), 0)
        self.assertIn("wikidata", res_fast.providers_used)
        self.assertIn("Abdul Hamid II", res_fast.web_context)

        # Deep mode (allow_ephemeral_enrich=True) enriches because no wikipedia.org hit yet
        res_deep = orch.search(
            "Usmoniylar imperiyasida qizil sulton kim edi?",
            knowledge_lane="general_rag",
            allow_ephemeral_enrich=True,
        )
        self.assertTrue(res_deep.ok)
        self.assertEqual(len(eph_calls), 1)
        self.assertIn("ephemeral_deep", res_deep.providers_used)
        self.assertGreaterEqual(len(res_deep.hits), 2)

        # Immediate cancellation skips all providers
        res_cancel = orch.search(
            "Usmoniylar imperiyasida qizil sulton kim edi?",
            cancel_check=lambda: True,
        )
        self.assertFalse(res_cancel.ok)
        self.assertEqual(res_cancel.sufficiency_reason, "cancelled")

    def test_06_e2e_chat_stream_drops_offtopic_presearch_and_recovers_via_web_search_tool(self):
        class _TwoPassToolLLM:
            def __init__(self):
                self.prompts = []
                self.calls = 0

            def create_completion(self, **kwargs):
                prompt = str(kwargs.get("prompt") or "")
                stream = bool(kwargs.get("stream", True))
                self.prompts.append(prompt)
                self.calls += 1
                if prompt.rstrip().endswith("<think>"):
                    text = "Aniq manba yetishmayapti, web_search bilan qidirib tekshiraman."
                elif '<tool_response name="web_search">' not in prompt:
                    text = (
                        '<tool_call>{"name": "web_search", "arguments": '
                        '{"query": "Battle of Ankara 1402 Timur Bayezid"}}</tool_call>'
                    )
                else:
                    text = (
                        "1402-yil 20-iyulda bo'lib o'tgan Anqara jangida Amir Temur "
                        "Usmonli sultoni Boyazid Yildirim ustidan g'alaba qozongan."
                    )
                if stream:
                    def _gen():
                        yield {"choices": [{"text": text, "finish_reason": "stop"}]}
                    return _gen()
                return {"choices": [{"text": text, "finish_reason": "stop"}]}

        search_queries = []

        def _mock_live_web(query, max_results=4, timeout=3.0):
            search_queries.append(query)
            if "Battle of Ankara" in query:
                return {
                    "ok": True,
                    "results": [
                        {
                            "title": "Battle of Ankara",
                            "url": "https://en.wikipedia.org/wiki/Battle_of_Ankara",
                            "snippet": "The Battle of Ankara was fought on 20 July 1402 between Timur and Bayezid I.",
                            "source": "en.wikipedia.org",
                        }
                    ],
                    "web_context": (
                        "<web_context>\n"
                        "- [en.wikipedia.org] Battle of Ankara: fought on 20 July 1402 between Timur and Bayezid I.\n"
                        "</web_context>"
                    ),
                    "warning": "",
                }
            # Pre-search returns ONLY off-topic noise ("Texas" + "Encyclopædia Britannica")
            return {
                "ok": True,
                "results": [
                    {
                        "title": "Texas",
                        "url": "https://en.wikipedia.org/wiki/Texas",
                        "snippet": "Texas is a state in the United States.",
                        "source": "en.wikipedia.org",
                    },
                    {
                        "title": "Encyclopædia Britannica",
                        "url": "https://en.wikipedia.org/wiki/Encyclop%C3%A6dia_Britannica",
                        "snippet": "General knowledge English-language encyclopaedia.",
                        "source": "en.wikipedia.org",
                    },
                ],
                "web_context": "<web_context>\n- Texas\n- Encyclopædia Britannica\n</web_context>",
                "warning": "",
            }

        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_web = app_mod.live_web_search
        prev_eph = app_mod._ephemeral_deep_web_search
        try:
            mock_llm = _TwoPassToolLLM()
            rt.llm = mock_llm
            app_mod.live_web_search = _mock_live_web
            app_mod._ephemeral_deep_web_search = lambda q, max_results=3, timeout_sec=2.0: {
                "ok": False,
                "results": [],
            }

            q_ankara = "1402-yilgi Anqara jangida Amir Temur va Boyazid Yildirim o'rtasidagi jang natijasi qanday bo'lgan?"
            # Substring regression check: 'boya' inside 'Boyazid' MUST NOT trigger memory recall
            self.assertFalse(app_mod._is_memory_recall_query(q_ankara))
            self.assertTrue(app_mod._is_memory_recall_query("boya nima degan edim?"))

            resp = app_mod.chat_stream_completion(
                app_mod.ChatRequest(
                    message=q_ankara,
                    session_id="test-orch-e2e-ankara",
                    mode="standard",
                    ephemeral_search=True,
                    client_request_id="orch-e2e-1",
                ),
                SimpleNamespace(headers={}),
            )
            events = _collect_sse_events(resp.body_iterator)
            final_text = "".join(e.get("text", "") for e in events if e.get("type") == "token")

            # Pass 1 MUST NOT be polluted by "Texas" or "Encyclopædia Britannica"
            self.assertGreaterEqual(mock_llm.calls, 2)
            self.assertGreaterEqual(len(search_queries), 2)
            self.assertNotIn("Texas is a state", mock_llm.prompts[0])
            self.assertNotIn("Encyclopædia Britannica", mock_llm.prompts[0])
            # Final pass MUST contain the grounded Battle of Ankara evidence from model's web_search tool
            self.assertIn('<tool_response name="web_search">', mock_llm.prompts[-1])
            self.assertIn("Battle of Ankara", mock_llm.prompts[-1])
            self.assertIn("Amir Temur", final_text)
            self.assertTrue(any("Battle of Ankara" in q for q in search_queries))
        finally:
            rt.llm = prev_llm
            app_mod.live_web_search = prev_web
            app_mod._ephemeral_deep_web_search = prev_eph
            try:
                app_mod.delete_chat_session_completely("test-orch-e2e-ankara")
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
