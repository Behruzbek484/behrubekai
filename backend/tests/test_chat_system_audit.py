"""
Regression tests for chat history, request dispatch/cancellation persistence,
hardware governor thresholds, Uzbek NLP explanation routing, workspace gating,
and adaptive Think/Answer token budgets.
"""
import asyncio
import os
import sys
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app as backend_app
import sql_engine
import system_monitor
import uzbek_nlp


class TestChatSystemAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sql_engine.init_db()

    def test_uzbek_explanation_queries_route_to_factual_not_casual(self):
        pure_explanation_queries = [
            "Yomg'ir qanday hosil bo'ladi va nega momaqaldiroq chalinadi?",
            "Inson xotirasi qanday ishlaydi, misol bilan izohlab ber?",
            "Iqtisodiyotda inflyatsiya sababi nimada?",
        ]
        for q in pure_explanation_queries:
            nlp = uzbek_nlp.analyze_uzbek_query(q)
            self.assertEqual(
                nlp["intent"],
                "factual",
                f"Expected factual intent for '{q}', got {nlp['intent']}",
            )
            profile = backend_app.classify_chat_profile(q, nlp)
            self.assertEqual(
                profile,
                "factual_or_general",
                f"Expected factual_or_general profile for '{q}', got {profile}",
            )

        tech_explanation_queries = [
            "Keshlash nega kerak va amaliyotda qanday foydasi bor?",
            "Dasturda xotira sizib chiqishining sababi nimada?",
            "Event loop ishlash prinsipini sodda misol bilan izohlab ber",
            "Nega indeks qo'yilmasa SQL so'rovi sekinlashadi?",
        ]
        for q in tech_explanation_queries:
            nlp = uzbek_nlp.analyze_uzbek_query(q)
            self.assertIn(
                nlp["intent"],
                ("factual", "hybrid_analysis"),
                f"Expected factual or hybrid_analysis intent for '{q}', got {nlp['intent']}",
            )
            profile = backend_app.classify_chat_profile(q, nlp)
            self.assertNotEqual(
                profile,
                "casual",
                f"Technical explanation '{q}' must NEVER fall back to casual",
            )

        for casual_q in ("Salom", "Rahmat", "Xo'p", "Hazil ayt"):
            nlp = uzbek_nlp.analyze_uzbek_query(casual_q)
            self.assertEqual(
                backend_app.classify_chat_profile(casual_q, nlp),
                "casual",
                f"Expected casual for '{casual_q}'",
            )

    def test_intent_hint_does_not_false_trigger_continuity_on_new_topic(self):
        # Standalone question containing "bu" or "sababi" must NOT latch onto prior topic
        hint_standalone = uzbek_nlp.build_uzbek_intent_hint(
            "PostgreSQL da bu indeks sekinlashuvining sababi nima?",
            prior_user_topic="Amir Temur tarixi",
            prior_assistant_topic="Amir Temur 1336-yilda tug'ilgan.",
        )
        self.assertNotIn("Kontekst davomiyligi", hint_standalone)

        # Short conceptual question must NOT latch onto prior topic
        hint_short_new = uzbek_nlp.build_uzbek_intent_hint(
            "Docker nima?",
            prior_user_topic="Amir Temur tarixi",
            prior_assistant_topic="Amir Temur 1336-yilda tug'ilgan.",
        )
        self.assertNotIn("Kontekst davomiyligi", hint_short_new)

        # Genuine anaphoric follow-up MUST attach continuity
        hint_followup = uzbek_nlp.build_uzbek_intent_hint(
            "Uning asosiy afzalliklari nimalardan iborat?",
            prior_user_topic="Redis cache haqida",
            prior_assistant_topic="Redis tezkor in-memory xotira bazasi.",
        )
        self.assertIn("Kontekst davomiyligi", hint_followup)

    def test_colloquial_hint_skips_apostrophe_only_diffs_and_caps_length(self):
        # Only apostrophe omission -> no redundant full prompt echo
        self.assertEqual(
            uzbek_nlp.build_uzbek_colloquial_hint("Ozbek tili boyicha batafsil malumot ber"),
            "",
        )
        # Real SMS shorthand -> concise hint returned
        shorthand_hint = uzbek_nlp.build_uzbek_colloquial_hint("nma qvosz tuwunmadim qb ber")
        self.assertIn("[Adabiy imlo:", shorthand_hint)
        self.assertIn("tushunmadim", shorthand_hint)

    def test_ram_governor_stays_green_under_normal_8b_model_footprint(self):
        class FakeMem:
            total = 12 * 1024**3
            available = int(2.3 * 1024**3)
            used = total - available
            percent = 80.8

        with system_monitor._DIAG_CACHE_LOCK:
            system_monitor._LAST_DIAG_RESULT = None
            system_monitor._LAST_DIAG_TS = 0.0

        with patch.object(system_monitor.psutil, "virtual_memory", return_value=FakeMem()), patch.object(
            system_monitor.psutil, "cpu_percent", return_value=15.0
        ):
            diag = system_monitor.get_realtime_diagnostics(
                BACKEND_DIR, fast=True, active_threads=3, ctx_size=8192
            )
            self.assertEqual(diag["ram"]["status"], "green")
            self.assertEqual(diag["governor_mode"], "full_performance")

    def test_adaptive_token_budget_generous_for_explanations_and_thinking(self):
        q = "Closure qanday ishlaydi, misol bilan tushuntir?"
        nlp = uzbek_nlp.analyze_uzbek_query(q)
        profile = backend_app.classify_chat_profile(q, nlp)
        ans, think = backend_app.compute_adaptive_token_budget(
            q,
            nlp,
            profile,
            available_ctx_tokens=6000,
            effective_thinking=True,
        )
        self.assertGreaterEqual(ans, 1400)
        self.assertGreaterEqual(think, 450)
        self.assertLessEqual(ans + think, 6000)

        # Tight context + Think enabled must still reserve healthy answer budget
        ans_tight, think_tight = backend_app.compute_adaptive_token_budget(
            q,
            nlp,
            profile,
            available_ctx_tokens=1600,
            effective_thinking=True,
        )
        self.assertGreaterEqual(ans_tight, 850)
        self.assertLessEqual(ans_tight + think_tight, 1600)

    def test_workspace_relevance_prevents_general_questions_hijacking_react_agent(self):
        proj = {
            "id": 1,
            "title": "Todo Ilova",
            "files": {
                "index.html": "<div id='app'></div>",
                "style.css": "body { color: #fff; }",
                "app.js": "console.log('ready');",
            },
        }
        # General questions while project is open must NOT route to workspace
        for general_q in (
            "Closure nima va amaliyotda nega kerak?",
            "Python va Go ni solishtirib maslahat ber",
            "SQLite WAL rejimi qanday ishlaydi?",
        ):
            self.assertFalse(
                backend_app.is_query_relevant_to_workspace(
                    general_q,
                    session_id="project_1",
                    active_proj=proj,
                    workspace_files=proj["files"],
                ),
                f"General query should NOT trigger workspace context: {general_q}",
            )

        # Workspace-targeted queries MUST route to workspace
        for ws_q in (
            "app.js dagi xatoni tuzatib ber",
            "bunga dark mode tugmasini qo'sh",
            "Todo sahifasining dizaynini yangila",
        ):
            self.assertTrue(
                backend_app.is_query_relevant_to_workspace(
                    ws_q,
                    session_id="project_1",
                    active_proj=proj,
                    workspace_files=proj["files"],
                ),
                f"Workspace query SHOULD trigger workspace context: {ws_q}",
            )

    def test_cancelled_stream_before_tokens_leaves_zero_orphan_user_rows(self):
        sid = "test_audit_no_orphan_session"
        sql_engine.clear_chat_history(sid)
        try:
            class FakeCancelledLLM:
                def create_completion(self, **kwargs):
                    raise backend_app._LlamaEvalCancelled("eval preempted")

            rt = backend_app.runtime
            orig_llm = rt.llm
            orig_status = rt.status
            rt.llm = FakeCancelledLLM()
            rt.status = "ready"
            try:
                req = backend_app.ChatRequest(
                    message="Bekor qilingan test savol",
                    session_id=sid,
                    history=[],
                    thinking_mode=False,
                )
                with patch.object(rt, "is_cancelled", side_effect=[False, True, True, True]):
                    resp = backend_app.chat_stream_completion(req, raw_request=None)

                    async def _drain():
                        out = []
                        async for ch in resp.body_iterator:
                            out.append(ch)
                        return out

                    asyncio.run(_drain())
            finally:
                rt.llm = orig_llm
                rt.status = orig_status

            rows = sql_engine.get_chat_history(sid, limit=20)
            # Hard Invariant #2: foydalanuvchi xabari va to'xtatilgan javob juftligi tarixda qoladi
            # (yetim user qatori yoki bo'sh assistant qatori qolmasligi shart).
            self.assertEqual(
                [r["role"] for r in rows],
                ["user", "assistant"],
                f"Expected balanced user + cancelled assistant pair, got {rows}",
            )
            self.assertIn("to'xtatildi", rows[1]["content"].lower())
        finally:
            sql_engine.clear_chat_history(sid)

    def test_session_memory_skips_unchanged_db_writes(self):
        sid = "test_audit_mem_skip"
        sql_engine.clear_chat_history(sid)
        turns = [
            {"role": "user", "content": "Mening ismim Azizbek"},
            {"role": "assistant", "content": "Salom, Azizbek!"},
        ]
        try:
            s1 = sql_engine.update_and_get_session_memory(sid, turns)
            self.assertIn("Azizbek", s1)
            # Second identical call should return same summary without error or mutation
            s2 = sql_engine.update_and_get_session_memory(sid, turns)
            self.assertEqual(s1, s2)
        finally:
            sql_engine.clear_chat_history(sid)


if __name__ == "__main__":
    unittest.main()
