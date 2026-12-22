"""
3-bosqich (Phase 3) kompleks testlari:
  1. Wikidata boyitilgan pasporti (bog'langan QID lar: P31/P17/P53/P39/P276 1 ta batched so'rovda).
  2. OpenAlex (ilmiy/akademik) va MDN Web Docs (frontend/Web API) kalitsiz provayderlari va qat'iy darvozalari.
  3. SearchOrchestrator parallel fan-out (konkurent tezlik, xato izolyatsiyasi, tezkor cancel).
  4. Deterministik Fakt-Karta sintezatori (`[Pasport]` + `[Asosiy dalillar]` + `[Jadval]`, shovqin/URL tozalash, <=500/<=700 token).
  5. 50–60 tokenlik `session_topic_digests` xulosalari (saqlash, exclude_query, migrate, delete, history strip, tag sanitizer).
  6. Ko'p burilishli (multi-turn) mocked `app.chat_stream_completion` integratsiya testi + KV-cache statik `messages[0]`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.parse

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import chat_memory as cm
import extra_search_providers as esp
import search_orchestrator as so
import session_web_cache as swc
import wikidata_provider as wp


class TestWikidataRichPassport(unittest.TestCase):
    def test_linked_qids_resolved_in_single_batch_call(self) -> None:
        calls: list[str] = []

        def fake_http_get(url: str, *, timeout: float = 2.0) -> str:
            calls.append(url)
            parsed = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            action = (parsed.get("action") or [""])[0]
            if action == "wbsearchentities":
                return json.dumps({
                    "search": [
                        {
                            "id": "Q8467",
                            "label": "Umar",
                            "description": "second Rashidun caliph (r. 634–644)",
                        }
                    ]
                })
            if action == "wbgetentities":
                props = (parsed.get("props") or [""])[0]
                if "claims" in props:
                    return json.dumps({
                        "entities": {
                            "Q8467": {
                                "labels": {"uz": {"value": "Umar ibn Xattob"}, "en": {"value": "Umar"}},
                                "descriptions": {"en": {"value": "second Rashidun caliph (r. 634–644)"}},
                                "aliases": {"uz": [{"value": "Al-Foruq"}]},
                                "claims": {
                                    "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q5"}}}}],
                                    "P27": [{"mainsnak": {"datavalue": {"value": {"id": "Q12490507"}}}}],
                                    "P39": [{"mainsnak": {"datavalue": {"value": {"id": "Q131401"}}}}],
                                    "P569": [{"mainsnak": {"datavalue": {"value": {"time": "+0583-00-00T00:00:00Z"}}}}],
                                    "P570": [{"mainsnak": {"datavalue": {"value": {"time": "+0644-11-03T00:00:00Z"}}}}],
                                },
                            }
                        }
                    })
                # Batched linked labels call
                return json.dumps({
                    "entities": {
                        "Q5": {"labels": {"uz": {"value": "inson"}, "en": {"value": "human"}}},
                        "Q12490507": {"labels": {"en": {"value": "Rashidun Caliphate"}}},
                        "Q131401": {"labels": {"uz": {"value": "Xalifa"}, "en": {"value": "Caliph"}}},
                    }
                })
            return "{}"

        hits = wp.wikidata_search_provider(
            "Umar ibn Hattob Quddus",
            max_results=1,
            knowledge_lane="general_rag",
            http_get_fn=fake_http_get,
        )
        self.assertEqual(len(hits), 1)
        h = hits[0]
        self.assertIn("Rashidun Caliphate", h["snippet"])
        self.assertIn("Xalifa", h["snippet"])
        self.assertIn("583", h["snippet"])
        self.assertIn("644-11-03", h["snippet"])
        self.assertIn("Al-Foruq", h["snippet"])
        self.assertTrue(h.get("passport"))
        self.assertIn("Lavozim: Xalifa", h["passport"])
        # Linked labels resolved in exactly 1 batched wbgetentities(props=labels) call
        label_calls = [u for u in calls if "props=labels" in u and "claims" not in u]
        self.assertEqual(len(label_calls), 1)


class TestExtraSearchProviders(unittest.TestCase):
    def test_openalex_abstract_reconstruction_and_gating(self) -> None:
        # Non-academic history query must skip OpenAlex without making any HTTP call
        called = []

        def guard_http(url: str, *, timeout: float = 2.0) -> str:
            called.append(url)
            return json.dumps({
                "results": [
                    {
                        "id": "https://openalex.org/W123",
                        "doi": "https://doi.org/10.1000/crispr-test",
                        "title": "CRISPR-Cas9 Genome Editing Advances",
                        "publication_year": 2024,
                        "cited_by_count": 145,
                        "is_retracted": False,
                        "primary_location": {
                            "landing_page_url": "https://nature.com/articles/crispr-2024",
                            "source": {"display_name": "Nature Biotechnology"},
                        },
                        "abstract_inverted_index": {
                            "CRISPR": [0],
                            "enables": [1],
                            "precise": [2],
                            "DNA": [3],
                            "editing": [4],
                            "in": [5],
                            "human": [6],
                            "cells.": [7],
                        },
                    },
                    {
                        "id": "https://openalex.org/W999",
                        "title": "Retracted Bad Study",
                        "is_retracted": True,
                        "abstract_inverted_index": {"Bad": [0]},
                    },
                ]
            })

        self.assertEqual(
            esp.openalex_search_provider("Amir Temur Anqara jangi", knowledge_lane="general_rag", http_get_fn=guard_http),
            [],
        )
        self.assertEqual(
            esp.openalex_search_provider("CRISPR genetika tadqiqot", knowledge_lane="live_news", http_get_fn=guard_http),
            [],
        )
        self.assertEqual(called, [])

        hits = esp.openalex_search_provider(
            "CRISPR DNK genetika tadqiqot",
            knowledge_lane="general_rag",
            http_get_fn=guard_http,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["source"], "openalex.org")
        self.assertIn("CRISPR enables precise DNA editing in human cells.", hits[0]["snippet"])
        self.assertIn("2024", hits[0]["snippet"])
        self.assertIn("Nature Biotechnology", hits[0]["snippet"])

    def test_mdn_docs_provider_and_gating(self) -> None:
        called = []

        def fake_mdn(url: str, *, timeout: float = 2.0) -> str:
            called.append(url)
            return json.dumps({
                "documents": [
                    {
                        "title": "AbortController",
                        "mdn_url": "/en-US/docs/Web/API/AbortController",
                        "summary": "The AbortController interface represents a controller object that allows you to abort one or more Web requests as and when desired.",
                    }
                ]
            })

        # Must skip non-tech_rag or non-web queries
        self.assertEqual(
            esp.mdn_docs_search_provider("AbortController fetch", knowledge_lane="general_rag", http_get_fn=fake_mdn),
            [],
        )
        self.assertEqual(
            esp.mdn_docs_search_provider("PostgreSQL vacuum analyze", knowledge_lane="tech_rag", http_get_fn=fake_mdn),
            [],
        )
        self.assertEqual(called, [])

        hits = esp.mdn_docs_search_provider(
            "JavaScript fetch AbortController qanday ishlaydi",
            knowledge_lane="tech_rag",
            http_get_fn=fake_mdn,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["source"], "developer.mozilla.org")
        self.assertEqual(hits[0]["url"], "https://developer.mozilla.org/en-US/docs/Web/API/AbortController")
        self.assertIn("abort one or more Web requests", hits[0]["snippet"])


class TestParallelFanOutOrchestrator(unittest.TestCase):
    def test_parallel_fanout_runs_concurrently_and_isolates_errors(self) -> None:
        def slow_live(query: str, max_results: int = 4, timeout: float = 3.0):
            time.sleep(0.18)
            return {
                "ok": True,
                "results": [
                    {
                        "title": "Siege of Jerusalem (636–637)",
                        "url": "https://en.wikipedia.org/wiki/Siege_of_Jerusalem_(636%E2%80%93637)",
                        "snippet": "In 637, Caliph Umar ibn al-Khattab entered Jerusalem and accepted its surrender from Patriarch Sophronius.",
                        "source": "en.wikipedia.org",
                    }
                ],
                "web_context": "",
                "warning": "",
            }

        def slow_wikidata(query: str, max_results: int = 2, timeout: float = 2.0, knowledge_lane: str = "general_rag"):
            time.sleep(0.18)
            return [
                {
                    "title": "Umar ibn Xattob [Wikidata Q8467]",
                    "url": "https://www.wikidata.org/wiki/Q8467",
                    "snippet": "second Rashidun caliph. Lavozim: Xalifa. Tug'ilgan: 583; Vafot etgan: 644.",
                    "passport": "Umar ibn Xattob: second Rashidun caliph; Lavozim: Xalifa; Tug'ilgan: 583; Vafot etgan: 644",
                    "source": "wikidata.org",
                }
            ]

        def failing_provider(query: str, max_results: int = 2, timeout: float = 2.0, knowledge_lane: str = "general_rag"):
            time.sleep(0.05)
            raise RuntimeError("simulated transient network failure")

        orch = so.SearchOrchestrator(
            live_web_fn=slow_live,
            extra_providers=[("wikidata", slow_wikidata), ("flaky", failing_provider)],
        )
        t0 = time.monotonic()
        res = orch.search(
            "Quddus Umar ibn Hattob",
            knowledge_lane="general_rag",
            max_results=4,
            timeout=2.5,
            use_token_budget_packer=True,
        )
        elapsed = time.monotonic() - t0

        self.assertTrue(res.ok)
        # Sequential would be >= 0.41s; parallel should complete well under 0.34s
        self.assertLess(elapsed, 0.34, f"Fan-out should run in parallel, took {elapsed:.3f}s")
        self.assertIn("live_web", res.providers_used)
        self.assertIn("wikidata", res.providers_used)
        self.assertIn("[Pasport]", res.web_context)
        self.assertIn("[Asosiy dalillar]", res.web_context)
        self.assertIn("637", res.web_context)

    def test_parallel_fanout_honors_cancellation(self) -> None:
        stop_flag = {"cancelled": False}

        def hanging_live(query: str, max_results: int = 4, timeout: float = 3.0):
            time.sleep(0.6)
            return {"ok": True, "results": []}

        def trigger_cancel(query: str, max_results: int = 2, timeout: float = 2.0, knowledge_lane: str = "general_rag"):
            time.sleep(0.06)
            stop_flag["cancelled"] = True
            return []

        orch = so.SearchOrchestrator(
            live_web_fn=hanging_live,
            extra_providers=[("canceller", trigger_cancel)],
        )
        t0 = time.monotonic()
        res = orch.search(
            "Umar ibn Hattob",
            timeout=2.5,
            cancel_check=lambda: stop_flag["cancelled"],
        )
        elapsed = time.monotonic() - t0
        self.assertFalse(res.ok)
        self.assertEqual(res.sufficiency_reason, "cancelled")
        self.assertLess(elapsed, 0.35)


class TestFactCardAndSessionDigests(unittest.TestCase):
    def test_fact_card_cleans_boilerplate_strips_urls_and_respects_budget(self) -> None:
        hits = [
            {
                "title": "Umar ibn Xattob [Wikidata Q8467]",
                "url": "https://www.wikidata.org/wiki/Q8467",
                "source": "wikidata.org",
                "passport": "Umar ibn Xattob: Ikkinchi roshidun xalifasi; Davlat: Rashidun Caliphate; Tug'ilgan: 583; Vafot etgan: 644",
                "snippet": "Ikkinchi roshidun xalifasi. Tug'ilgan: 583; Vafot etgan: 644.",
            },
            {
                "title": "Siege of Jerusalem (636–637)",
                "url": "https://en.wikipedia.org/wiki/Siege_of_Jerusalem_(636%E2%80%93637)?utm_source=long_tracker_param_123456",
                "source": "en.wikipedia.org",
                "section": "Surrender",
                "snippet": (
                    "Umar ibn al-Khattab (Arabic: عمر بن الخطاب, romanized: ʿUmar ibn al-Khaṭṭāb; c. 583–644) "
                    "entered Jerusalem in 637 [1][2] and signed the Pact of Umar with Patriarch Sophronius [citation needed]. "
                    "Under Umar's caliphate (634–644), the city came peacefully under Muslim control in 637 CE. "
                    + " ".join(f"Extra historical background sentence number {i} about 637 Jerusalem." for i in range(1, 20))
                ),
            },
        ]

        packed = swc.pack_hits_to_token_budget(
            "Quddus Umar ibn Hattob nazoratiga qachon o'tgan?",
            hits,
            max_tokens=500,
        )
        self.assertTrue(packed.startswith("<web_context>"))
        self.assertTrue(packed.endswith("</web_context>"))
        self.assertIn("[Pasport]", packed)
        self.assertIn("[Asosiy dalillar]", packed)
        # Noisy wiki etymology, citation brackets, and verbose inline URLs are stripped
        self.assertNotIn("Arabic:", packed)
        self.assertNotIn("romanized:", packed)
        self.assertNotIn("[1]", packed)
        self.assertNotIn("[citation needed]", packed)
        self.assertNotIn("https://", packed)
        # Key facts and dates preserved
        self.assertIn("637", packed)
        self.assertIn("Sophronius", packed)
        self.assertLessEqual(swc.estimate_uzbek_tokens(packed), 500)

    def test_topic_digests_store_exclude_migrate_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "session_cache_test.db")
            sid = "chat-phase3-digest-1"
            proj_sid = "project_777"

            hits_a = [
                {
                    "title": "Siege of Jerusalem (636–637)",
                    "url": "https://en.wikipedia.org/wiki/Siege_of_Jerusalem_(636%E2%80%93637)",
                    "source": "en.wikipedia.org",
                    "snippet": "In 637 CE, Caliph Umar ibn al-Khattab entered Jerusalem and accepted its peaceful surrender from Patriarch Sophronius.",
                }
            ]
            hits_b = [
                {
                    "title": "Battle of Ankara",
                    "url": "https://en.wikipedia.org/wiki/Battle_of_Ankara",
                    "source": "en.wikipedia.org",
                    "snippet": "The Battle of Ankara was fought on 20 July 1402 between Timur and Ottoman Sultan Bayezid I near Ankara.",
                }
            ]

            swc.store_session_web_hits(sid, hits_a, query="Quddus Umar ibn Hattob", db_path=db_path)
            swc.store_session_web_hits(sid, hits_b, query="Anqara jangi 1402", db_path=db_path)

            # Excluding Ankara query should return only Jerusalem digest, strictly <= 60 tokens per bullet
            notes = swc.get_session_topic_digests(
                sid,
                max_items=3,
                max_tokens_per_item=60,
                exclude_query="Anqara jangi 1402",
                db_path=db_path,
            )
            self.assertIn("<session_search_notes>", notes)
            self.assertIn("637", notes)
            self.assertNotIn("1402", notes)
            bullet_lines = [ln for ln in notes.splitlines() if ln.startswith("- ")]
            self.assertEqual(len(bullet_lines), 1)
            self.assertLessEqual(swc.estimate_uzbek_tokens(bullet_lines[0]), 60)

            # Migration preserves digests
            swc.migrate_session_web_cache(sid, proj_sid, db_path=db_path)
            notes_proj = swc.get_session_topic_digests(proj_sid, max_items=3, db_path=db_path)
            self.assertIn("637", notes_proj)
            self.assertIn("1402", notes_proj)

            # Deletion wipes chunks + digests completely
            swc.delete_session_web_cache(sid, db_path=db_path)
            self.assertEqual(swc.get_session_topic_digests(sid, db_path=db_path), "")

    def test_chat_memory_strips_session_search_notes_and_sanitizer_cleans_leaks(self) -> None:
        raw = "Salom\n\n<session_search_notes>\n- Quddus: 637-yil.\n</session_search_notes>\n\nAsosiy matn"
        self.assertEqual(cm.strip_ephemeral_context_blocks(raw), "Salom\n\nAsosiy matn")

        import app as app_mod
        leaked = "Oldingi <session_search_notes> dagi ma'lumotlarga ko'ra 637-yilda bo'lgan."
        cleaned = app_mod.sanitize_internal_system_mentions(leaked)
        self.assertNotIn("session_search_notes", cleaned.lower())


class TestMultiTurnDigestAndStaticSystemPrompt(unittest.TestCase):
    def test_multi_turn_injects_compact_digest_and_preserves_static_system_prompt(self) -> None:
        import app as app_mod

        sid = f"chat-phase3-e2e-{int(time.time() * 1000)}"
        captured_prompts: list[str] = []

        class _MockLLM:
            def tokenize(self, b: bytes):
                return [1] * max(1, len(b) // 3)

            def create_completion(self, **kwargs):
                prompt = str(kwargs.get("prompt") or "")
                stream = bool(kwargs.get("stream", True))
                captured_prompts.append(prompt)
                text = "Qisqa aniq javob."
                if stream:
                    def _gen():
                        yield {"choices": [{"text": text, "finish_reason": "stop"}]}
                    return _gen()
                return {"choices": [{"text": text, "finish_reason": "stop"}]}

        def fake_live_web(query: str, max_results: int = 4, timeout: float = 3.0):
            ql = query.lower()
            if "quddus" in ql or "umar" in ql:
                return {
                    "ok": True,
                    "results": [
                        {
                            "title": "Siege of Jerusalem (636–637)",
                            "url": "https://en.wikipedia.org/wiki/Siege_of_Jerusalem_(636%E2%80%93637)",
                            "snippet": "In 637 CE, Caliph Umar ibn al-Khattab entered Jerusalem and accepted its surrender from Patriarch Sophronius.",
                            "source": "en.wikipedia.org",
                        }
                    ],
                    "web_context": "",
                    "warning": "",
                }
            return {
                "ok": True,
                "results": [
                    {
                        "title": "Battle of Ankara",
                        "url": "https://en.wikipedia.org/wiki/Battle_of_Ankara",
                        "snippet": "The Battle of Ankara was fought on 20 July 1402 between Amir Timur and Ottoman Sultan Bayezid I.",
                        "source": "en.wikipedia.org",
                    }
                ],
                "web_context": "",
                "warning": "",
            }

        orig_llm = app_mod.runtime.llm
        orig_live = app_mod.live_web_search
        orig_wd = app_mod.wikidata_search_provider
        orig_oa = app_mod.openalex_search_provider
        orig_mdn = app_mod.mdn_docs_search_provider
        try:
            app_mod.runtime.llm = _MockLLM()
            app_mod.live_web_search = fake_live_web
            app_mod.wikidata_search_provider = lambda *a, **kw: []
            app_mod.openalex_search_provider = lambda *a, **kw: []
            app_mod.mdn_docs_search_provider = lambda *a, **kw: []

            class _FakeRequest:
                headers: dict[str, str] = {}

                async def is_disconnected(self) -> bool:
                    return False

            async def _run_turn(prompt_text: str) -> None:
                req = app_mod.ChatRequest(
                    message=prompt_text,
                    session_id=sid,
                    use_rag=False,
                    ephemeral_search=True,
                    chat_mode="fast",
                )
                resp = app_mod.chat_stream_completion(req, _FakeRequest())
                async for _chunk in resp.body_iterator:
                    pass

            asyncio.run(_run_turn("Quddus shahri Umar ibn Hattob davrida qachon olingan?"))
            asyncio.run(_run_turn("Anqara jangi 1402-yilda kimlar o'rtasida bo'lgan?"))

            self.assertGreaterEqual(len(captured_prompts), 2)
            p1, p2 = captured_prompts[0], captured_prompts[-1]

            # Hard Invariant #4: ChatML <|im_start|>system ... <|im_end|> prefix must stay 100% static!
            sys1 = p1.split("<|im_end|>", 1)[0]
            sys2 = p2.split("<|im_end|>", 1)[0]
            self.assertEqual(sys1, sys2)
            self.assertNotIn("<session_search_notes>", sys2)
            self.assertNotIn("<web_context>\n", sys2)

            # Turn 2 dynamic user turn receives compact <session_search_notes> for Turn 1 + fresh <web_context> for Turn 2
            last_user_block = p2.rsplit("<|im_start|>user\n", 1)[-1]
            self.assertIn("<session_search_notes>", last_user_block)
            self.assertIn("637", last_user_block)
            self.assertIn("<web_context>", last_user_block)
            self.assertIn("1402", last_user_block)

            # Turn 1's full <web_context> must NOT accumulate in Turn 2's prior history turns!
            after_system = p2.split("<|im_end|>", 1)[1]
            prior_history_turns = after_system.rsplit("<|im_start|>user\n", 1)[0]
            self.assertNotIn("<web_context>", prior_history_turns)
            self.assertNotIn("<session_search_notes>", prior_history_turns)
        finally:
            app_mod.runtime.llm = orig_llm
            app_mod.live_web_search = orig_live
            app_mod.wikidata_search_provider = orig_wd
            app_mod.openalex_search_provider = orig_oa
            app_mod.mdn_docs_search_provider = orig_mdn
            app_mod.delete_chat_session_completely(sid)
            self.assertEqual(swc.get_session_topic_digests(sid), "")

    def test_greeting_omits_fast_no_intro_hint_and_adds_natural_salom_cue(self) -> None:
        import app as app_mod

        sid = f"chat-greeting-fix-{int(time.time() * 1000)}"
        captured: list[str] = []

        class _MockLLM:
            def tokenize(self, b: bytes):
                return [1] * max(1, len(b) // 3)

            def create_completion(self, **kwargs):
                captured.append(str(kwargs.get("prompt") or ""))
                def _gen():
                    yield {"choices": [{"text": "Salom! Qanday yordam bera olaman?", "finish_reason": "stop"}]}
                return _gen()

        class _FakeReq:
            headers: dict[str, str] = {}

            async def is_disconnected(self) -> bool:
                return False

        orig_llm = app_mod.runtime.llm
        try:
            app_mod.runtime.llm = _MockLLM()

            async def _run(msg: str, mode: str) -> None:
                req = app_mod.ChatRequest(message=msg, session_id=sid, mode=mode)
                resp = app_mod.chat_stream_completion(req, _FakeReq())
                async for _ in resp.body_iterator:
                    pass

            asyncio.run(_run("Salom", "fast"))
            asyncio.run(_run("Rahmat", "standard"))

            self.assertEqual(len(captured), 2)
            # 1) Fast mode greeting MUST NOT include "kirish so'zlarisiz" and MUST include [Salomlashuv:
            p_salom_user = captured[0].rsplit("<|im_start|>user\n", 1)[-1]
            self.assertNotIn("kirish so'zlarisiz", p_salom_user)
            self.assertIn("[Salomlashuv:", p_salom_user)
            # 2) Short social turn ("Rahmat") gets [Qisqa suhbat:
            p_rahmat_user = captured[1].rsplit("<|im_start|>user\n", 1)[-1]
            self.assertIn("[Qisqa suhbat:", p_rahmat_user)
            # 3) Static system prompt unchanged across turns
            self.assertEqual(captured[0].split("<|im_end|>", 1)[0], captured[1].split("<|im_end|>", 1)[0])
        finally:
            app_mod.runtime.llm = orig_llm
            app_mod.delete_chat_session_completely(sid)


if __name__ == "__main__":
    unittest.main()
