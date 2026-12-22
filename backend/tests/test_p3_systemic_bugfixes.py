import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import agent_tools  # noqa: E402
import app as app_mod  # noqa: E402
import pipeline_router as pr  # noqa: E402
import sql_engine  # noqa: E402
import web_search as ws  # noqa: E402
from sandbox import WorkspaceSandbox  # noqa: E402


class TestSystemicBugfixes(unittest.TestCase):
    def test_historical_and_geo_queries_not_hijacked_into_uz_news(self):
        non_news_queries = [
            "Buxoro amirligi oxirgi amiri kim bolgan?",
            "1920-yilda Buxoro amirligining oxirgi amiri kim edi?",
            "Temuriylar davlatining oxirgi hukmdori kim?",
            "Xiva xonligining oxirgi xoni kim edi?",
            "Amir Temur so'nggi yurishi qaysi edi?",
            "Python kursi qancha davom etadi?",
            "Buxoro aholisi qancha?",
            "O'zbekiston chegaradosh davlatlari qaysilar?",
            "Toshkent metropoliteni qachon ochilgan?",
        ]
        for q in non_news_queries:
            self.assertFalse(
                ws.is_uzbekistan_news_or_law_query(q),
                f"Tarixiy/ensiklopedik/ta'lim savoli UZ news RSS ga tushmasligi kerak: {q}",
            )

        true_news_queries = [
            "Bugun O'zbekistonda qanday yangiliklar bor?",
            "Dollar kursi bugun qancha?",
            "Toshkentda ertaga ob-havo qanday bo'ladi?",
            "O'zbekiston mehnat kodeksi qarori",
            "Toshkent hokimi kim?",
            "O'zbekistonda yangi soliq qonuni qachon kuchga kiradi?",
        ]
        for q in true_news_queries:
            self.assertTrue(
                ws.is_uzbekistan_news_or_law_query(q),
                f"Joriy yangilik/qonun/kurs/ob-havo savoli UZ news/law bo'lishi kerak: {q}",
            )

    def test_pipeline_router_live_news_and_historical_rag_fallback(self):
        # Ta'lim kursi hech qachon valyuta kursi (live_news) bo'lmasligi shart
        self.assertFalse(pr.is_live_news_query("Python kursi qancha davom etadi?"))
        lane_py, _, _ = pr.classify_knowledge_lane("Python kursi qancha davom etadi?")
        self.assertNotEqual(lane_py, "live_news")

        # Tarixiy 'oxirgi'/'so'nggi' savollar 'news_or_realtime' emas, 'rag_fallback' bo'lishi kerak
        hist_cases = [
            "Buxoro amirligi oxirgi amiri kim bolgan?",
            "1920-yilda Buxoro amirligining oxirgi amiri kim edi?",
            "Temuriylar davlatining oxirgi hukmdori kim?",
            "Xiva xonligining oxirgi xoni kim edi?",
            "Amir Temur so'nggi yurishi qaysi edi?",
        ]
        for q in hist_cases:
            lane, _, _ = pr.classify_knowledge_lane(q)
            self.assertEqual(lane, "general_rag", f"Tarixiy savol general_rag bo'lishi kerak: {q}")
            trig, reason = pr.should_trigger_live_web_search(
                q,
                rag_hits_count=0,
                rag_top_confidence=0,
                knowledge_lane=lane,
            )
            self.assertTrue(trig, f"Oflayn RAG=0 da Wikipedia fallback ishlashi kerak: {q}")
            self.assertEqual(reason, "rag_fallback", f"Tarixiy savol news_or_realtime bo'lmasligi kerak: {q} -> {reason}")

        # _build_uz_wiki_search_query ortiqcha savol so'zlarini tozalaydi
        self.assertEqual(
            ws._build_uz_wiki_search_query("Buxoro amirligi oxirgi amiri kim bolgan?"),
            "Buxoro amirligi amiri",
        )

    def test_delete_chat_message_by_id_preserves_other_session_fts5(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "test_data.db")
            with patch.object(sql_engine, "DB_PATH", tmp_db):
                sql_engine.init_db()
                msg_a = sql_engine.create_chat_message_returning_id(
                    "sess_a", "user", "Samarqand Registon maydoni tarixi haqida"
                )
                self.assertGreater(msg_a, 0)

                # Boshqa sessiya ID bilan o'chirishga urinish — False qaytarishi va FTS5 ni buzmasligi shart
                wrong_del = sql_engine.delete_chat_message_by_id(msg_a, "sess_b")
                self.assertFalse(wrong_del)

                conn = sqlite3.connect(tmp_db)
                try:
                    fts_cnt = conn.execute(
                        "SELECT COUNT(*) FROM chat_history_fts WHERE rowid = ?", (msg_a,)
                    ).fetchone()[0]
                    self.assertEqual(fts_cnt, 1, "Noto'g'ri session_id bilan FTS5 qatori o'chib ketmasligi shart!")
                finally:
                    conn.close()

                # To'g'ri sessiya ID bilan o'chirish — ikkala jadvaldan ham o'chiradi
                right_del = sql_engine.delete_chat_message_by_id(msg_a, "sess_a")
                self.assertTrue(right_del)
                conn = sqlite3.connect(tmp_db)
                try:
                    fts_cnt_after = conn.execute(
                        "SELECT COUNT(*) FROM chat_history_fts WHERE rowid = ?", (msg_a,)
                    ).fetchone()[0]
                    self.assertEqual(fts_cnt_after, 0)
                finally:
                    conn.close()

    def test_sql_verifier_handles_semicolons_in_strings_and_comments_and_strips_fences(self):
        valid_sql = (
            "-- Izoh; ichida nuqta-vergul\n"
            "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT);\n"
            "/* Blok; izoh */ INSERT INTO notes (id, body) VALUES (1, 'salom; dunyo; test');\n"
        )
        res_ok = agent_tools._verify_other_formats_before_write("schema.sql", valid_sql)
        self.assertIsNone(res_ok, f"Yaroqli SQL rad etilmasligi kerak edi: {res_ok}")

        bad_sql = "SELEC * FORM broken_table;"
        res_bad = agent_tools._verify_other_formats_before_write("broken.sql", bad_sql)
        self.assertIsNotNone(res_bad)
        self.assertTrue(res_bad.get("blocking"))
        self.assertEqual(res_bad.get("rejected_reason"), "sql_syntax_error")

        sandbox = WorkspaceSandbox({})
        toolset = agent_tools.AgentToolset(sandbox, allow_file_mutations=True)
        write_res = toolset.write_or_patch_file(
            "index.html",
            mode="write",
            content="```html\n<!DOCTYPE html>\n<html><body><h1>Salom</h1></body></html>\n```",
        )
        self.assertTrue(write_res.get("ok"), f"Fence tozalab yozish muvaffaqiyatli bo'lishi kerak: {write_res}")
        self.assertFalse(sandbox.files["index.html"].startswith("```"))

    def test_cancel_current_scoped_to_session_id_without_killing_other_sessions(self):
        rt = app_mod.LlamaCppRuntime()
        req_a, ep_a = rt.start_session_request("sess_A", client_request_id="cid-A")
        req_b, ep_b = rt.start_session_request("sess_B", client_request_id="cid-B")
        rt.set_lock_holder("sess_A", req_a, ep_a)

        _, did_cancel = rt.cancel_current(client_request_id=None, session_id="sess_A")
        self.assertTrue(did_cancel)
        self.assertTrue(rt.is_cancelled("sess_A", req_a, ep_a))
        self.assertEqual(rt._c_abort_flag.value, 1)
        self.assertFalse(rt.is_cancelled("sess_B", req_b, ep_b), "Boshqa sessiya bekor qilinmasligi kerak!")

    def test_stream_job_o1_coalescing_and_compaction(self):
        job = app_mod._StreamJob("job-1", "sess-1")
        job.publish(f"data: {json.dumps({'type': 'live_file_update', 'path': 'app.js', 'content': 'v1'})}\n\n")
        job.publish(f"data: {json.dumps({'type': 'token', 'text': 'hello '})}\n\n")
        job.publish(f"data: {json.dumps({'type': 'live_file_update', 'path': 'app.js', 'content': 'v2'})}\n\n")
        job.publish(f"data: {json.dumps({'type': 'done', 'finish_reason': 'stop'})}\n\n")
        job.mark_done()

        replayed = list(job.iter_events(after_seq=0))
        payloads = [json.loads(chunk[6:].strip()) for chunk in replayed if chunk.startswith("data: ")]
        file_updates = [p for p in payloads if p.get("type") == "live_file_update"]
        self.assertEqual(len(file_updates), 1)
        self.assertEqual(file_updates[0]["content"], "v2")
        seqs = [p["_seq"] for p in payloads]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(job.last_seq(), seqs[-1])

    def test_offline_rag_isolates_uzbek_lang_style_guides_from_historical_queries(self):
        import offline_rag_db as odb

        q_hist = "tarixda qizil sulton laqabi kimga berilgan mashhur"
        self.assertFalse(odb.is_uzbek_lang_query(q_hist))
        hist_hits = odb.search_offline_rag(q_hist, top_k=3, db_path_override=odb.RAG_DB_PATH)
        self.assertEqual(
            hist_hits,
            [],
            f"Tarixiy laqab savoliga uzbek_lang uslubiyat kartalari tushmasligi kerak: {[h.get('title') for h in hist_hits]}",
        )

        q_style = "amalga oshirishni ta'minlaydi kalka to'g'ri me'yor uslub"
        self.assertTrue(odb.is_uzbek_lang_query(q_style))
        style_hits = odb.search_offline_rag(q_style, top_k=2, db_path_override=odb.RAG_DB_PATH)
        self.assertTrue(style_hits, "Haqiqiy o'zbek tili uslub/kalka savoliga karta topilishi shart")
        self.assertEqual(style_hits[0].get("domain"), "uzbek_lang")

    def test_epithet_query_cleaning_translation_and_exact_phrase_ranking(self):
        q = "tarixda qizil sulton laqabi kimga berilgan mashhur"
        self.assertTrue(ws._is_epithet_or_nickname_query(q))
        self.assertEqual(ws._build_uz_wiki_search_query(q), "qizil sulton")
        self.assertEqual(ws._build_english_fallback_query(q), "Red Sultan")
        self.assertEqual(ws._build_russian_fallback_query(q), "Красный султан")
        self.assertEqual(
            ws._build_english_fallback_query("tarixda temir xonim laqabi kimga berilgan"),
            "Iron Lady",
        )

        # Mocked ranking: Abdul Hamid II (exact phrase + nicknamed context) MUST outrank banknote table hit
        candidates = [
            {
                "title": "Ummon riali",
                "url": "https://uz.wikipedia.org/wiki/Ummon_riali",
                "snippet": "Ummon riali — pul birligi. [Mos parcha: 5 rial Qizil Sulton Qobus bin Said]",
                "source": "uz.wikipedia.org",
                "domain": "uz.wikipedia.org",
            },
            {
                "title": "Abdul Hamid II",
                "url": "https://en.wikipedia.org/wiki/Abdul_Hamid_II",
                "snippet": (
                    "Abdul Hamid II (1842-1918) was the 34th sultan of the Ottoman Empire... "
                    '[Mos parcha: he was nicknamed the "Red Sultan" or "Bloody Abdul".]'
                ),
                "source": "en.wikipedia.org",
                "domain": "en.wikipedia.org",
            },
        ]
        ranked = ws._rank_and_dedupe_results(
            candidates,
            max_results=2,
            prefer_encyclopedia=True,
            query=q,
        )
        self.assertEqual(ranked[0]["title"], "Abdul Hamid II")

    def test_wikipedia_api_uses_quoted_phrase_and_preserves_srsnippet(self):
        q = "tarixda qizil sulton laqabi kimga berilgan mashhur"
        captured_urls = []
        fake_payload = json.dumps(
            {
                "query": {
                    "search": [
                        {
                            "pageid": 101,
                            "title": "Abdul Hamid II",
                            "snippet": 'he was nicknamed the "<span class="searchmatch">Red</span> <span class="searchmatch">Sultan</span>" or "Bloody Abdul".',
                        }
                    ],
                    "pages": {
                        "101": {
                            "pageid": 101,
                            "index": 1,
                            "title": "Abdul Hamid II",
                            "extract": (
                                "Abdul Hamid II (21 September 1842 - 10 February 1918) was the 34th sultan "
                                "of the Ottoman Empire from 1876 to 1909, and the last sultan to exert "
                                "effective control over the fracturing state. " + ("Historical details. " * 25)
                            ),
                        }
                    },
                }
            }
        )

        def _fake_get(url, **kwargs):
            captured_urls.append(url)
            return fake_payload

        with patch.object(ws, "_http_get_text", side_effect=_fake_get):
            hits = ws._search_en_wikipedia_api(q, max_results=2, timeout=2.0)

        self.assertEqual(len(hits), 1)
        self.assertIn("%22Red%20Sultan%22", captured_urls[0])
        self.assertIn("Mos parcha:", hits[0]["snippet"])
        self.assertIn("Red Sultan", hits[0]["snippet"])
        ctx = ws.format_web_context_block(hits)
        self.assertIn("Abdul Hamid II", ctx)
        self.assertIn("Red Sultan", ctx)

    def test_followup_search_skips_complaint_retry_turns_to_original_topic(self):
        orig_q = (
            "1402-yilgi Anqara jangida Amir Temur va Usmonli sultoni Boyazid Yildirim "
            "qo'shinlarining urush taktikasi va jang natijasini tahlil qilib ber."
        )
        complaint_q = "bergan malumotlarin xato qaytadan qidirib ko'r"
        self.assertTrue(ws.is_followup_search_command(complaint_q))
        self.assertTrue(ws.is_followup_search_command("qidirib ko'r internetdan"))

        history = [
            {"role": "user", "content": orig_q},
            {"role": "assistant", "content": "1402-yilgi Anqara jangida..."},
            {"role": "user", "content": complaint_q},
            {"role": "assistant", "content": "(Javob to'xtatildi)"},
        ]
        resolved_q, is_fu = ws.resolve_contextual_search_query("qidirib ko'r internetdan", history)
        self.assertTrue(is_fu)
        self.assertEqual(resolved_q, orig_q)
        self.assertIn("Battle of Ankara", ws._build_english_fallback_query(orig_q))


class TestModelDrivenWebSearchAndCapabilities(unittest.TestCase):
    def test_static_prompt_has_capability_awareness_and_fits_budget(self):
        prompt = pr.STATIC_LAYER1_SYSTEM_PROMPT
        self.assertLessEqual(len(prompt), 1850)
        self.assertIn("web_search", prompt)
        self.assertIn("<web_context>", prompt)
        self.assertIn("jonli preview", prompt.lower())
        self.assertNotIn("json", prompt.lower())
        self.assertNotIn("<file", prompt.lower())

        legacy_builtin = (
            "Sen tajribali Senior dasturchi va aniq bilim beruvchi shaxsiy yordamchisan. "
            "Bugun 2026-yil 3-dekabr. 2025 va 2026-yil voqealari allaqachon bo'lib o'tgan haqiqiy faktdir. "
            "Faqat aniq fakt, shaxs, asar, sana yoki statistika topilmasa nom to'qima. "
            "4. Toza yakuniy javob: ichki bosqichlarni ishlatma."
        )
        upgraded = pr.sanitize_system_prompt(legacy_builtin)
        self.assertEqual(upgraded, pr.STATIC_LAYER1_SYSTEM_PROMPT)

    def test_should_enable_model_web_search_tool_matrix(self):
        base = dict(
            web_search_enabled=True,
            chat_run_mode="standard",
            knowledge_lane="general_rag",
            effective_workspace_active=False,
            is_webapp_req=False,
            is_project_code_task=False,
            is_continue_last=False,
            is_davom_et_msg=False,
            is_tiny_greeting=False,
            is_meta_self_q=False,
            is_direct_conv_q=False,
            is_pure_coding_puzzle=False,
            is_memory_recall_query=False,
            is_followup_search_req=False,
            has_offline_rag_hits=False,
        )
        self.assertTrue(pr.should_enable_model_web_search_tool(**base))
        self.assertTrue(pr.should_enable_model_web_search_tool(**{**base, "chat_run_mode": "think"}))
        self.assertTrue(pr.should_enable_model_web_search_tool(**{**base, "knowledge_lane": "live_news"}))
        self.assertTrue(pr.should_enable_model_web_search_tool(**{**base, "knowledge_lane": "tech_rag", "has_offline_rag_hits": False}))
        self.assertFalse(pr.should_enable_model_web_search_tool(**{**base, "knowledge_lane": "tech_rag", "has_offline_rag_hits": True}))
        self.assertFalse(pr.should_enable_model_web_search_tool(**{**base, "chat_run_mode": "fast"}))
        self.assertFalse(pr.should_enable_model_web_search_tool(**{**base, "web_search_enabled": False}))
        self.assertFalse(pr.should_enable_model_web_search_tool(**{**base, "is_meta_self_q": True}))
        self.assertFalse(pr.should_enable_model_web_search_tool(**{**base, "is_tiny_greeting": True}))
        self.assertFalse(pr.should_enable_model_web_search_tool(**{**base, "effective_workspace_active": True}))
        self.assertFalse(pr.should_enable_model_web_search_tool(**{**base, "is_pure_coding_puzzle": True}))
        self.assertFalse(pr.should_enable_model_web_search_tool(**{**base, "is_continue_last": True}))
        self.assertTrue(pr.should_enable_model_web_search_tool(**{**base, "is_direct_conv_q": True, "is_followup_search_req": True}))

    def test_extract_model_web_search_queries_formats_and_dedup(self):
        import react_agent as ra

        raw1 = '<tool_call>{"name": "web_search", "arguments": {"query": "Abdul Hamid II Red Sultan"}}</tool_call>'
        self.assertEqual(ra.extract_model_web_search_queries(raw1), ["Abdul Hamid II Red Sultan"])

        raw2 = (
            '<tool_call>{"name": "web_search", "arguments": {"query": "Battle of Ankara 1402"}}</tool_call>\n'
            '<tool_call>{"name": "web_search", "arguments": {"query": "battle of ankara 1402"}}</tool_call>\n'
            '<tool_call>{"name": "search_web", "arguments": {"q": "Timur Bayezid I tactics"}}</tool_call>\n'
            '<tool_call>{"name": "web_search", "arguments": {"query": "Third query skipped"}}</tool_call>'
        )
        self.assertEqual(
            ra.extract_model_web_search_queries(raw2, max_queries=2),
            ["Battle of Ankara 1402", "Timur Bayezid I tactics"],
        )

        raw_xml = '<tool name="web_search">Abdul Hamid II</tool>'
        self.assertEqual(ra.extract_model_web_search_queries(raw_xml), ["Abdul Hamid II"])

        raw_other = '<tool_call>{"name": "write_or_patch_file", "arguments": {"path": "a.py", "content": "x"}}</tool_call>'
        self.assertEqual(ra.extract_model_web_search_queries(raw_other), [])

    def test_e2e_model_driven_web_search_two_pass_and_zero_leak(self):
        import app as app_mod

        class _SeqMockLLM:
            def __init__(self, responses):
                self._responses = list(responses)
                self.prompts = []

            def create_completion(self, prompt="", stream=True, **kwargs):
                self.prompts.append(prompt)
                idx = min(len(self.prompts) - 1, len(self._responses) - 1)
                text = self._responses[idx]

                def _gen():
                    for piece in (text[:24], text[24:]):
                        if piece:
                            yield {"choices": [{"text": piece, "finish_reason": None}]}
                    yield {"choices": [{"text": "", "finish_reason": "stop"}]}

                return _gen()

            def tokenize(self, b_text, add_bos=False):
                return [1] * max(1, len(b_text) // 4)

        def _parse_sse(iterator):
            async def _collect():
                items = []
                if hasattr(iterator, "__aiter__"):
                    async for ch in iterator:
                        items.append(ch)
                else:
                    for ch in iterator:
                        items.append(ch)
                return items

            out = []
            for chunk in asyncio.run(_collect()):
                s = chunk.decode("utf-8", errors="ignore") if isinstance(chunk, bytes) else str(chunk)
                for line in s.splitlines():
                    if line.startswith("data: "):
                        try:
                            out.append(json.loads(line[6:]))
                        except Exception:
                            pass
            return out

        sid = "test-model-ws-e2e-1"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_web = app_mod.live_web_search
        prev_rag = app_mod.retrieve_hybrid_knowledge
        seen_queries = []

        def _mock_web(query, max_results=4, timeout=3.0):
            seen_queries.append(query)
            if "abdul hamid" in query.lower():
                hits = [
                    {
                        "title": "Abdul Hamid II",
                        "snippet": "Abdul Hamid II was nicknamed the Red Sultan (Qizil Sulton) in Europe.",
                        "url": "https://en.wikipedia.org/wiki/Abdul_Hamid_II",
                        "source": "en.wikipedia.org",
                    }
                ]
                return {"ok": True, "results": hits, "web_context": ws.format_web_context_block(hits), "warning": ""}
            return {"ok": False, "results": [], "web_context": "", "warning": ""}

        try:
            app_mod.delete_chat_session_completely(sid)
            app_mod.live_web_search = _mock_web
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            mock_llm = _SeqMockLLM(
                [
                    '<tool_call>{"name": "web_search", "arguments": {"query": "Abdul Hamid II Red Sultan"}}</tool_call>',
                    "Tarixda «Qizil Sulton» laqabi Usmonli sultoni Abdulhamid II ga berilgan.",
                ]
            )
            rt.llm = mock_llm

            resp = app_mod.chat_stream_completion(
                app_mod.ChatRequest(
                    message="tarixda qizil sulton laqabi kimga berilgan?",
                    session_id=sid,
                    mode="standard",
                    client_request_id="test-mws-1",
                ),
                SimpleNamespace(headers={}),
            )
            events = _parse_sse(resp.body_iterator)

            self.assertEqual(len(mock_llm.prompts), 2)
            self.assertIn("web_search", mock_llm.prompts[0])
            self.assertIn("Abdul Hamid II Red Sultan", seen_queries)
            self.assertIn('<tool_response name="web_search">', mock_llm.prompts[1])
            self.assertIn("Abdul Hamid II", mock_llm.prompts[1])

            token_text = "".join(e.get("text", "") for e in events if e.get("type") == "token")
            self.assertIn("Abdulhamid II", token_text)
            self.assertNotIn("<tool_call>", token_text)
            self.assertNotIn('"web_search"', token_text)
            self.assertTrue(any(e.get("type") == "ephemeral_search_info" and e.get("persisted") is False for e in events))

            saved = app_mod.get_chat_history(sid, limit=10)
            assistant_msgs = [m["content"] for m in saved if m.get("role") == "assistant"]
            self.assertTrue(assistant_msgs)
            self.assertIn("Abdulhamid II", assistant_msgs[-1])
            self.assertNotIn("<tool_call>", assistant_msgs[-1])
        finally:
            rt.llm = prev_llm
            app_mod.live_web_search = prev_web
            app_mod.retrieve_hybrid_knowledge = prev_rag
            app_mod.delete_chat_session_completely(sid)

    def test_e2e_model_driven_web_search_caps_at_two_rounds_and_skips_fast(self):
        import app as app_mod

        class _StubbornMockLLM:
            def __init__(self, responses):
                self._responses = list(responses)
                self.prompts = []

            def create_completion(self, prompt="", stream=True, **kwargs):
                self.prompts.append(prompt)
                idx = min(len(self.prompts) - 1, len(self._responses) - 1)
                text = self._responses[idx]

                def _gen():
                    yield {"choices": [{"text": text, "finish_reason": "stop"}]}

                return _gen()

            def tokenize(self, b_text, add_bos=False):
                return [1] * max(1, len(b_text) // 4)

        def _parse_sse(iterator):
            async def _collect():
                items = []
                if hasattr(iterator, "__aiter__"):
                    async for ch in iterator:
                        items.append(ch)
                else:
                    for ch in iterator:
                        items.append(ch)
                return items

            out = []
            for chunk in asyncio.run(_collect()):
                s = chunk.decode("utf-8", errors="ignore") if isinstance(chunk, bytes) else str(chunk)
                for line in s.splitlines():
                    if line.startswith("data: "):
                        try:
                            out.append(json.loads(line[6:]))
                        except Exception:
                            pass
            return out

        sid_cap = "test-model-ws-cap"
        sid_fast = "test-model-ws-fast"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_web = app_mod.live_web_search
        prev_rag = app_mod.retrieve_hybrid_knowledge
        try:
            for s in (sid_cap, sid_fast):
                app_mod.delete_chat_session_completely(s)
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            app_mod.live_web_search = lambda q, max_results=4, timeout=3.0: {
                "ok": False,
                "results": [],
                "web_context": "",
                "warning": "",
            }

            # 1) Model har safar yangi tool_call chiqarsa ham maks 2 raundda to'xtaydi va bo'sh qolmaydi
            stubborn_llm = _StubbornMockLLM(
                [
                    '<tool_call>{"name": "web_search", "arguments": {"query": "Round 1 query"}}</tool_call>',
                    '<tool_call>{"name": "web_search", "arguments": {"query": "Round 2 query"}}</tool_call>',
                    '<tool_call>{"name": "web_search", "arguments": {"query": "Round 3 must not run"}}</tool_call>',
                ]
            )
            rt.llm = stubborn_llm
            resp_cap = app_mod.chat_stream_completion(
                app_mod.ChatRequest(
                    message="tarixda noma'lum qadimiy shahar haqida ayt",
                    session_id=sid_cap,
                    mode="standard",
                    client_request_id="test-mws-cap",
                ),
                SimpleNamespace(headers={}),
            )
            ev_cap = _parse_sse(resp_cap.body_iterator)
            # Pass 1 + 2 tool rounds = 3 LLM calls total (never infinite)
            self.assertEqual(len(stubborn_llm.prompts), 3)
            final_tokens = "".join(e.get("text", "") for e in ev_cap if e.get("type") == "token")
            self.assertIn("topa olmadim", final_tokens.lower())
            self.assertNotIn("<tool_call>", final_tokens)

            # 2) Fast rejimda MODEL_WEB_SEARCH_TOOL_HINT kiritilmaydi va faqat 1-pass ishlaydi
            fast_llm = _StubbornMockLLM(["Qisqa javob."])
            rt.llm = fast_llm
            resp_fast = app_mod.chat_stream_completion(
                app_mod.ChatRequest(
                    message="tarixda qizil sulton laqabi kimga berilgan?",
                    session_id=sid_fast,
                    mode="fast",
                    client_request_id="test-mws-fast",
                ),
                SimpleNamespace(headers={}),
            )
            _parse_sse(resp_fast.body_iterator)
            self.assertEqual(len(fast_llm.prompts), 1)
            self.assertNotIn("[Jonli qidiruv vositasi:", fast_llm.prompts[0])
        finally:
            rt.llm = prev_llm
            app_mod.live_web_search = prev_web
            app_mod.retrieve_hybrid_knowledge = prev_rag
            for s in (sid_cap, sid_fast):
                app_mod.delete_chat_session_completely(s)

    def test_chat_memory_does_not_pin_one_off_short_answer_or_bleed_old_timeline(self):
        import chat_memory as cm

        turns = [
            {"role": "user", "content": "tarixda qizil sulton laqabi kimga berilgan"},
            {"role": "assistant", "content": 'Tarixda "Qizil Sulton" laqabi Abdülhamid II ga berilgan.'},
            {"role": "user", "content": "bergan malumotlarin xato qaytadan qidirib ko'r"},
            {"role": "assistant", "content": "*(Javob to'xtatildi)*"},
            {"role": "user", "content": "anqara jangida amir temur g'alaba qozongami yoki boyazid yildirim qisqa javob ber a/b"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "tarixda qaysi musulmon sulton quddusni ozod qilgan"},
            {"role": "assistant", "content": "Salohiddin Ayyubiy."},
            {"role": "user", "content": "yana bir sultonmi amirmi kimdir bor ediku quddusni egallagan"},
            {"role": "assistant", "content": "Salomiddin Ayyubiy."},
        ]
        mem = cm.extract_structured_session_memory(turns, active_window_count=4)
        self.assertEqual(mem["preferences"], [])
        self.assertFalse(mem["has_persistent_directives"])
        joined_tl = " ".join(mem["timeline"]).lower()
        self.assertNotIn("javob to'xtatildi", joined_tl)
        self.assertNotIn("bergan malumotlarin xato", joined_tl)

        # Oddiy yangi faktik savolda (explicit_recall=False, has_evicted_turns=False) eski "Qizil Sulton" sizmaydi
        block = cm.build_unified_memory_block(
            structured_memory=mem,
            recalled_matches=[],
            has_evicted_turns=False,
            explicit_recall=False,
            include_technical_memory=False,
        )
        self.assertNotIn("Qizil Sulton", block)
        self.assertNotIn("Uslub/murojaat talabi", block)

    def test_umar_jerusalem_and_disagreement_followup_routing_and_web_query(self):
        q_umar = "umar ibn al hattob quddusni nazoratiga olgan emasmi r.a"
        rd_umar = pr.route_user_request(q_umar)
        self.assertEqual(rd_umar.knowledge_lane, "general_rag")
        self.assertEqual(rd_umar.mode, "knowledge_rag")
        trig_u, _ = pr.should_trigger_live_web_search(
            q_umar,
            rag_hits_count=0,
            route_mode=rd_umar.mode,
            skip_rag_reason=rd_umar.skip_rag_reason,
            knowledge_lane=rd_umar.knowledge_lane,
        )
        self.assertTrue(trig_u)
        en_umar = ws._build_english_fallback_query(q_umar)
        self.assertIn("Umar ibn al-Khattab", en_umar)
        self.assertIn("Jerusalem", en_umar)

        q_yana = "yana bir sultonmi amirmi kimdir bor ediku quddusni egallagan"
        en_yana = ws._build_english_fallback_query(q_yana)
        self.assertIn("Jerusalem", en_yana)

        # "yo'q u boshqa edi" oldingi faktik savolga bog'lanadi; yolg'iz "yo'q" esa bog'lanmaydi
        self.assertTrue(ws.is_factual_disagreement_followup("yo'q u boshqa edi"))
        self.assertFalse(ws.is_factual_disagreement_followup("yo'q"))
        hist = [
            {"role": "user", "content": q_yana},
            {"role": "assistant", "content": "Salomiddin Ayyubiy."},
        ]
        res_q, is_fu = ws.resolve_contextual_search_query("yo'q u boshqa edi", hist)
        self.assertTrue(is_fu)
        self.assertEqual(res_q, q_yana)

        # Standard rejimda direct_llm bo'lsa ham (greeting/creative/meta bo'lmasa) model web_search vositasiga ega
        self.assertTrue(
            pr.should_enable_model_web_search_tool(
                web_search_enabled=True,
                chat_run_mode="standard",
                knowledge_lane="direct_llm",
                effective_workspace_active=False,
                is_webapp_req=False,
                is_project_code_task=False,
                is_continue_last=False,
                is_davom_et_msg=False,
                is_tiny_greeting=False,
                is_meta_self_q=False,
                is_direct_conv_q=False,
                is_pure_coding_puzzle=False,
                is_memory_recall_query=False,
                is_followup_search_req=False,
                has_offline_rag_hits=False,
                is_creative_or_editing=False,
                is_formal_or_translation=False,
            )
        )
        self.assertFalse(
            pr.should_enable_model_web_search_tool(
                web_search_enabled=True,
                chat_run_mode="standard",
                knowledge_lane="direct_llm",
                effective_workspace_active=False,
                is_webapp_req=False,
                is_project_code_task=False,
                is_continue_last=False,
                is_davom_et_msg=False,
                is_tiny_greeting=False,
                is_meta_self_q=False,
                is_direct_conv_q=False,
                is_pure_coding_puzzle=False,
                is_memory_recall_query=False,
                is_followup_search_req=False,
                has_offline_rag_hits=False,
                is_creative_or_editing=True,
                is_formal_or_translation=False,
            )
        )


if __name__ == "__main__":
    unittest.main()



