"""
Yagona burilish rejalashtiruvchisi (`turn_planner.py`) uchun birlik testlari:
- `analyze_turn_signals` bir martalik hisoblash va asosiy yo'nalish signallari
- `resolve_followup_search` xotira eslash, workspace va faktik e'tiroz chegaralari
- `plan_web_search` jonli qidiruv, bo'sh-qidiruv himoyasi (`emit_empty_web_guard`),
  model `web_search` tool ruxsati va aniq `reason` satrlari
"""

import os
import sys
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline_router as pr
import turn_planner as tp


class TestTurnPlanner(unittest.TestCase):
    def test_analyze_turn_signals_single_pass_core_cases(self):
        s_mem = tp.analyze_turn_signals(
            "Men oldin senga nima degan edim?",
            memory_recall_fn=lambda _: True,
        )
        self.assertTrue(s_mem.is_memory_recall)
        self.assertFalse(s_mem.is_live_news)

        s_meta = tp.analyze_turn_signals("Sen kimsan?", memory_recall_fn=lambda _: False)
        self.assertTrue(s_meta.is_meta_self)
        self.assertTrue(s_meta.is_assistant_self)
        self.assertTrue(s_meta.is_direct_conv)

        s_cur = tp.analyze_turn_signals("100 dollar necha som", memory_recall_fn=lambda _: False)
        self.assertTrue(s_cur.is_live_news)

        s_greet = tp.analyze_turn_signals("Salom!", memory_recall_fn=lambda _: False)
        self.assertTrue(s_greet.is_simple_greeting)
        self.assertFalse(s_greet.is_live_news)

        s_health = tp.analyze_turn_signals(
            "Bugun haroratim 38.5 daraja chiqdi, boshim og'riyapti",
            memory_recall_fn=lambda _: False,
        )
        self.assertTrue(s_health.is_personal_health)
        self.assertFalse(s_health.is_live_news)

        s_creative = tp.analyze_turn_signals(
            "Bahor haqida kichik she'r yozib ber",
            memory_recall_fn=lambda _: False,
        )
        self.assertTrue(s_creative.is_creative_or_editing)

        s_recent = tp.analyze_turn_signals(
            "2026 yilda O'zbekistonda nimalar bo'ldi?",
            memory_recall_fn=lambda _: False,
        )
        self.assertTrue(s_recent.has_recent_year)

    def test_analyze_turn_signals_calls_classifiers_once(self):
        with (
            patch.object(tp, "is_meta_or_self_query", wraps=pr.is_meta_or_self_query) as m_meta,
            patch.object(tp, "is_conversational_or_direct_llm_query", wraps=pr.is_conversational_or_direct_llm_query) as m_conv,
            patch.object(tp, "is_creative_or_text_editing_request", wraps=pr.is_creative_or_text_editing_request) as m_cr,
            patch.object(tp, "is_formal_letter_or_translation_or_coding", wraps=pr.is_formal_letter_or_translation_or_coding) as m_fm,
        ):
            tp.analyze_turn_signals("Amir Temur kim?", memory_recall_fn=lambda _: False)
            self.assertEqual(m_meta.call_count, 1)
            self.assertEqual(m_conv.call_count, 1)
            self.assertEqual(m_cr.call_count, 1)
            self.assertEqual(m_fm.call_count, 1)

    def test_resolve_followup_search_guards(self):
        mem_sig = tp.analyze_turn_signals("Oldin nima degandim?", memory_recall_fn=lambda _: True)
        rd_simple = pr.RouteDecision(
            mode="simple_chat",
            use_rag=False,
            tools_mode="none",
            skip_rag_reason="memory_recall",
            normalized_rag_query="",
            knowledge_lane="direct_llm",
        )
        res_mem = tp.resolve_followup_search(
            mem_sig,
            prior_turns=[{"role": "user", "content": "Javohir Sindarov kim?"}],
            route_decision=rd_simple,
            effective_workspace_active=False,
            resolve_contextual_fn=lambda q, _: ("Javohir Sindarov kim?", True),
            is_disagreement_fn=lambda _: False,
            is_followup_cmd_fn=lambda _: True,
        )
        self.assertFalse(res_mem.is_followup_search)
        self.assertEqual(res_mem.reason, "skip:memory_recall")

        ws_sig = tp.analyze_turn_signals("tekshirib ber", memory_recall_fn=lambda _: False)
        res_ws = tp.resolve_followup_search(
            ws_sig,
            prior_turns=[{"role": "user", "content": "Javohir Sindarov"}],
            route_decision=rd_simple,
            effective_workspace_active=True,
            resolve_contextual_fn=lambda q, _: ("Javohir Sindarov", True),
            is_disagreement_fn=lambda _: False,
            is_followup_cmd_fn=lambda _: True,
        )
        self.assertFalse(res_ws.is_followup_search)
        self.assertEqual(res_ws.reason, "skip:workspace_no_web_cue")

        dis_sig = tp.analyze_turn_signals("yo'q noto'g'ri", memory_recall_fn=lambda _: False)
        res_dis = tp.resolve_followup_search(
            dis_sig,
            prior_turns=[{"role": "user", "content": "Javohir Sindarov shaxmat olimpiadasi 2026"}],
            route_decision=pr.RouteDecision(
                mode="simple_chat",
                use_rag=False,
                tools_mode="none",
                skip_rag_reason="direct",
                normalized_rag_query="",
                knowledge_lane="direct_llm",
            ),
            effective_workspace_active=False,
            resolve_contextual_fn=lambda q, _: ("Javohir Sindarov shaxmat olimpiadasi 2026", True),
            is_disagreement_fn=lambda _: True,
            is_followup_cmd_fn=lambda _: False,
        )
        self.assertTrue(res_dis.is_followup_search)
        self.assertEqual(res_dis.route_decision.knowledge_lane, "live_news")
        self.assertTrue(res_dis.reason.startswith("followup:disagreement_promote_"))

    def _base_plan_kwargs(self, rd, **overrides):
        kwargs = dict(
            web_search_enabled=True,
            ephemeral_search_requested=True,
            route_decision=rd,
            combined_sources=[],
            is_followup_search_req=False,
            is_continue_last=False,
            is_davom_et_msg=False,
            is_tiny_greeting_early=False,
            is_pure_coding_puzzle=False,
            effective_workspace_active=False,
            is_webapp_req=False,
            is_host_repo_req=False,
            explicit_use_rag=False,
            is_cancelled=False,
            chat_run_mode="standard",
        )
        kwargs.update(overrides)
        return kwargs

    def test_plan_web_search_matrix(self):
        # 1. Strong offline facts_uz short query skips live web even when ephemeral_search=True
        sig_short = tp.analyze_turn_signals("Amir Temur kim?", memory_recall_fn=lambda _: False)
        rd_gen = pr.route_user_request(sig_short.raw)
        plan_offline = tp.plan_web_search(
            sig_short,
            **self._base_plan_kwargs(
                rd_gen,
                combined_sources=[{"title": "Amir Temur", "domain": "facts_uz", "confidence": 98}],
            ),
        )
        self.assertFalse(plan_offline.should_run_live_web)
        self.assertTrue(plan_offline.is_strong_offline_general)
        self.assertEqual(plan_offline.reason, "skip:strong_offline_general")
        self.assertFalse(plan_offline.emit_empty_web_guard)
        self.assertTrue(plan_offline.enable_model_web_tool)

        # 2. Live news triggers live web and emits empty-web guard if results empty
        sig_news = tp.analyze_turn_signals(
            "Javohir Sindarov shaxmat olimpiadasi 2026 yangiliklari",
            memory_recall_fn=lambda _: False,
        )
        rd_news = pr.route_user_request(sig_news.raw)
        plan_news = tp.plan_web_search(sig_news, **self._base_plan_kwargs(rd_news))
        self.assertTrue(plan_news.should_run_live_web)
        self.assertTrue(plan_news.emit_empty_web_guard)
        self.assertTrue(plan_news.reason.startswith("run:"))
        self.assertTrue(plan_news.enable_model_web_tool)

        # 3. explicit_use_rag suppresses live_news empty-web guard when web disabled
        plan_news_rag_only = tp.plan_web_search(
            sig_news,
            **self._base_plan_kwargs(rd_news, web_search_enabled=False, explicit_use_rag=True),
        )
        self.assertFalse(plan_news_rag_only.should_run_live_web)
        self.assertEqual(plan_news_rag_only.reason, "disabled:setting")
        self.assertFalse(plan_news_rag_only.emit_empty_web_guard)
        self.assertFalse(plan_news_rag_only.enable_model_web_tool)

        # 4. Memory recall never triggers live web or empty-web guard or web tool
        sig_mem = tp.analyze_turn_signals("Oldingi xabarimda nima degandim?", memory_recall_fn=lambda _: True)
        rd_mem = pr.route_user_request(sig_mem.raw, is_memory_recall=True)
        plan_mem = tp.plan_web_search(sig_mem, **self._base_plan_kwargs(rd_mem))
        self.assertFalse(plan_mem.should_run_live_web)
        self.assertFalse(plan_mem.emit_empty_web_guard)
        self.assertFalse(plan_mem.enable_model_web_tool)
        self.assertEqual(plan_mem.reason, "blocked:memory_recall")

        # 5. Fast mode disables model web_search tool while keeping auto live web intact
        plan_news_fast = tp.plan_web_search(
            sig_news,
            **self._base_plan_kwargs(rd_news, chat_run_mode="fast"),
        )
        self.assertTrue(plan_news_fast.should_run_live_web)
        self.assertFalse(plan_news_fast.enable_model_web_tool)

    def test_app_py_uses_turn_planner_without_dead_override(self):
        app_path = os.path.join(BACKEND_DIR, "app.py")
        sg_path = os.path.join(BACKEND_DIR, "stream_grounding.py")
        with open(app_path, "r", encoding="utf-8") as fh:
            app_src = fh.read()
        with open(sg_path, "r", encoding="utf-8") as fh:
            sg_src = fh.read()
        self.assertIn("from turn_planner import (", app_src, "app.py missing turn_planner import")
        self.assertIn("run_grounding_retrieval_stage(", app_src, "app.py missing run_grounding_retrieval_stage call")
        self.assertIn("plan_web_search_fn=plan_web_search", app_src, "app.py must wire plan_web_search into grounding")
        self.assertIn("web_plan = plan_web_search_fn(", sg_src, "stream_grounding.py missing web_plan = plan_web_search_fn(")
        self.assertIn("elif web_plan.emit_empty_web_guard:", sg_src, "stream_grounding.py missing empty_web_guard branch")
        self.assertIn("compute_model_web_tool_enabled(", app_src, "app.py missing compute_model_web_tool_enabled(")
        self.assertIn("followup_res = resolve_followup_search(", app_src, "app.py missing resolve_followup_search(")
        self.assertNotIn("route_decision = type(route_decision)(", app_src, "app.py still contains dead route_decision override")

    def test_common_live_media_cues_deduped_in_pipeline_router(self):
        self.assertTrue(hasattr(pr, "_COMMON_LIVE_MEDIA_CUES"))
        for cue in pr._COMMON_LIVE_MEDIA_CUES:
            self.assertIn(cue, pr._LIVE_WEB_NEWS_CUES)
            self.assertIn(cue, pr._PURE_LIVE_NEWS_CUES)


if __name__ == "__main__":
    unittest.main()
