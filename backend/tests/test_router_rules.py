"""Unit tests for the declarative Rule Registry in `router_rules.py` and `pipeline_router.py`."""

import os
import sys
import unittest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline_router as pr
from router_rules import (
    RouteContext,
    RoutingRule,
    WebGateContext,
    describe_rules,
    evaluate_route_rules,
    evaluate_web_gate_rules,
    sort_rules,
    trace_rules,
)


class TestRouterRulesCore(unittest.TestCase):
    def test_sort_rules_orders_by_priority_and_preserves_ties(self):
        rules = sort_rules((
            RoutingRule("late", 50, "late rule", lambda _: "late"),
            RoutingRule("tie_a", 10, "first tie", lambda _: None),
            RoutingRule("tie_b", 10, "second tie", lambda _: "tie_b"),
            RoutingRule("early", 5, "earliest", lambda _: None),
        ))
        self.assertEqual([r.name for r in rules], ["early", "tie_a", "tie_b", "late"])
        val, matched = trace_rules(object(), rules)
        self.assertEqual(val, "tie_b")
        self.assertEqual(matched, "tie_b")

    def test_sort_rules_rejects_duplicate_and_empty_names(self):
        with self.assertRaises(ValueError):
            sort_rules((
                RoutingRule("dup", 1, "first", lambda _: None),
                RoutingRule("dup", 2, "second", lambda _: None),
            ))
        with self.assertRaises(ValueError):
            sort_rules((RoutingRule("   ", 1, "empty", lambda _: None),))

    def test_registered_rules_are_sorted_unique_and_inspectable(self):
        for registry in (pr.ROUTE_RULES, pr.WEB_GATE_RULES):
            desc = describe_rules(registry)
            self.assertGreaterEqual(len(desc), 15)
            names = [item["name"] for item in desc]
            priorities = [item["priority"] for item in desc]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(priorities, sorted(priorities))
            self.assertTrue(all(item["description"] for item in desc))

    def test_default_fallback_when_no_rule_matches(self):
        empty = ()
        ctx = RouteContext(
            raw="salom",
            norm="salom",
            workspace_active=False,
            has_nonempty_files=False,
            explicit_use_rag=False,
            is_webapp_request=False,
            is_continue_last=False,
            is_standalone_code_problem=False,
            is_memory_recall=False,
            is_host_repo=False,
        )
        self.assertEqual(evaluate_route_rules(ctx, empty, default="fb"), "fb")
        wg_ctx = WebGateContext(
            raw="test query",
            norm="test query",
            route_mode="knowledge_rag",
            skip_rag_reason=None,
            knowledge_lane=None,
            rag_hits_count=1,
            rag_top_confidence=95,
        )
        self.assertEqual(evaluate_web_gate_rules(wg_ctx, empty), (False, "covered_by_offline_rag"))


class TestRouteUserRequestRegistry(unittest.TestCase):
    def test_continue_last_short_circuits(self):
        d = pr.route_user_request("davom et", is_continue_last=True, has_project=True, has_nonempty_files=True)
        self.assertEqual(d.mode, "simple_chat")
        self.assertEqual(d.skip_rag_reason, "continue_last")
        self.assertFalse(d.use_rag)

    def test_memory_recall_and_host_repo_direct(self):
        d_mem = pr.route_user_request("oldingi suhbatda nima dedim", is_memory_recall=True)
        self.assertEqual(d_mem.mode, "simple_chat")
        self.assertEqual(d_mem.skip_rag_reason, "memory_recall")
        self.assertEqual(d_mem.knowledge_lane, "direct_llm")

        d_repo = pr.route_user_request("app.py faylida nima bor", is_host_repo=True)
        self.assertEqual(d_repo.mode, "simple_chat")
        self.assertEqual(d_repo.skip_rag_reason, "host_repo")

    def test_greeting_and_meta_self(self):
        d_hi = pr.route_user_request("salom")
        self.assertEqual(d_hi.mode, "simple_chat")
        self.assertFalse(d_hi.use_rag)

        d_meta = pr.route_user_request("sen kimsan?")
        self.assertEqual(d_meta.mode, "simple_chat")
        self.assertEqual(d_meta.knowledge_lane, "direct_llm")

    def test_workspace_edit_vs_read_and_encyclopedic_bypass(self):
        d_edit = pr.route_user_request(
            "tugma rangini ko'k qilib o'zgartir",
            has_project=True,
            has_nonempty_files=True,
        )
        self.assertEqual(d_edit.mode, "workspace_edit")
        self.assertEqual(d_edit.tools_mode, "full")

        d_read = pr.route_user_request(
            "index.html faylida xato qayerda",
            has_project=True,
            has_nonempty_files=True,
        )
        self.assertEqual(d_read.mode, "workspace_read")
        self.assertEqual(d_read.tools_mode, "read_only")

        d_encyc = pr.route_user_request(
            "Ibn Sino kim bo'lgan?",
            has_project=True,
            has_nonempty_files=True,
        )
        self.assertEqual(d_encyc.mode, "knowledge_rag")
        self.assertTrue(d_encyc.use_rag)

    def test_live_news_route_outside_workspace(self):
        d_news = pr.route_user_request("bugun Toshkentda ob-havo qanday?")
        self.assertEqual(d_news.mode, "knowledge_rag")
        self.assertEqual(d_news.knowledge_lane, "live_news")
        self.assertFalse(d_news.use_rag)

    def test_trace_reports_expected_rule_names(self):
        ctx = RouteContext(
            raw="davom et",
            norm="davom et",
            workspace_active=True,
            has_nonempty_files=True,
            explicit_use_rag=False,
            is_webapp_request=False,
            is_continue_last=True,
            is_standalone_code_problem=False,
            is_memory_recall=False,
            is_host_repo=False,
        )
        decision, rule_name = trace_rules(ctx, pr.ROUTE_RULES)
        self.assertEqual(rule_name, "continue_last")
        self.assertEqual(decision.skip_rag_reason, "continue_last")


class TestWebGateRegistry(unittest.TestCase):
    def test_isolated_modes_and_lanes(self):
        self.assertEqual(
            pr.should_trigger_live_web_search("bugungi yangiliklar", route_mode="simple_chat"),
            (False, "mode:simple_chat"),
        )
        self.assertEqual(
            pr.should_trigger_live_web_search("bugungi yangiliklar", skip_rag_reason="manual"),
            (False, "skipped:manual"),
        )
        self.assertEqual(
            pr.should_trigger_live_web_search("Python dict qanday ishlaydi", knowledge_lane="tech_rag"),
            (False, "lane:tech_rag"),
        )
        self.assertEqual(
            pr.should_trigger_live_web_search("bugun ob-havo qanday", knowledge_lane="live_news"),
            (True, "news_or_realtime"),
        )

    def test_historical_entity_guard_blocks_live_news_cue(self):
        ok, reason = pr.should_trigger_live_web_search(
            "1370-yilda Amir Temur davrida nima sodir bo'lgan?",
            rag_hits_count=1,
            rag_top_confidence=90,
            knowledge_lane="general_rag",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "covered_by_offline_rag")

    def test_rag_fallback_and_low_conf(self):
        ok_miss, reason_miss = pr.should_trigger_live_web_search(
            "O'zbekiston poytaxti aholisi qancha?",
            rag_hits_count=0,
            rag_top_confidence=0,
            knowledge_lane="general_rag",
        )
        self.assertTrue(ok_miss)
        self.assertEqual(reason_miss, "rag_fallback")

        ok_low, reason_low = pr.should_trigger_live_web_search(
            "Amir Temur qachon tug'ilgan?",
            rag_hits_count=1,
            rag_top_confidence=45,
            knowledge_lane="general_rag",
        )
        self.assertTrue(ok_low)
        self.assertEqual(reason_low, "rag_fallback_low_conf")

    def test_local_time_and_arithmetic_stay_offline(self):
        self.assertEqual(
            pr.should_trigger_live_web_search("soat necha bo'ldi?"),
            (False, "local_system_time"),
        )
        self.assertEqual(
            pr.should_trigger_live_web_search("hisobla 125 * 48"),
            (False, "intent:pure_arithmetic"),
        )
        arith_rule = next(r for r in pr.WEB_GATE_RULES if r.name == "pure_arithmetic_guard")
        wg_ctx = WebGateContext(
            raw="125 * 48",
            norm="125 * 48",
            route_mode="knowledge_rag",
            skip_rag_reason=None,
            knowledge_lane="general_rag",
            rag_hits_count=0,
            rag_top_confidence=0,
        )
        self.assertEqual(arith_rule.match(wg_ctx), (False, "pure_arithmetic"))

    def test_topic_about_lookup_routes_to_rag_and_web_fallback(self):
        positives = (
            "javohir sindarov haqida",
            "nodirbek abdusattorov haqida",
            "ilon mask haqida",
            "samarqand haqida",
            "real madrid haqida",
            "javohir sindarov to'g'risida",
            "javohir sindarov bo'yicha ma'lumot",
        )
        for q in positives:
            with self.subTest(query=q):
                d = pr.route_user_request(q)
                self.assertEqual(d.mode, "knowledge_rag")
                self.assertEqual(d.knowledge_lane, "general_rag")
                self.assertTrue(d.use_rag)
                ok, reason = pr.should_trigger_live_web_search(
                    q,
                    rag_hits_count=0,
                    rag_top_confidence=0,
                    route_mode=d.mode,
                    skip_rag_reason=d.skip_rag_reason,
                    knowledge_lane=d.knowledge_lane,
                )
                self.assertTrue(ok)
                self.assertEqual(reason, "rag_fallback")

        negatives = (
            "o'zim haqimda",
            "sen haqingda",
            "bu haqida",
            "mening hayotim haqida she'r yoz",
        )
        for q in negatives:
            with self.subTest(negative=q):
                d = pr.route_user_request(q)
                self.assertEqual(d.mode, "simple_chat")
                self.assertEqual(d.knowledge_lane, "direct_llm")


if __name__ == "__main__":
    unittest.main()
