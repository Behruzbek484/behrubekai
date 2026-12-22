import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import sandbox_guard as sg  # noqa: E402
from stream_grounding import (  # noqa: E402
    GroundingRetrievalResult,
    build_preflight_and_workspace_grounding,
    run_grounding_retrieval_stage,
)
from stream_session import StreamTraceEmitter  # noqa: E402


class _FakeRuntime:
    def is_cancelled(self, *_a: Any, **_kw: Any) -> bool:
        return False

    def count_prompt_tokens(self, text: str) -> int:
        return max(1, len(text or "") // 4)


def _drain(gen: Any) -> tuple[List[Dict[str, Any]], Any]:
    events: List[Dict[str, Any]] = []
    try:
        while True:
            raw = next(gen)
            if isinstance(raw, str) and raw.startswith("data: "):
                events.append(json.loads(raw[6:].strip()))
    except StopIteration as stop:
        return events, stop.value


class TestStreamGroundingAndSandboxEnv(unittest.TestCase):
    def test_node_permission_probe_ignores_host_node_options(self) -> None:
        sg.get_node_permission_flag.cache_clear()
        sg.get_node_esm_hook_mode.cache_clear()
        with patch.dict(os.environ, {"NODE_OPTIONS": "--require /nonexistent/preload.cjs"}):
            flag = sg.get_node_permission_flag("node")
            esm_mode = sg.get_node_esm_hook_mode("node")
        self.assertIn(flag, ("--permission", "--experimental-permission", None))
        if flag is not None:
            self.assertIn(flag, ("--permission", "--experimental-permission"))
        self.assertIn(esm_mode, ("registerHooks", "register", "none"))

    def test_grounding_retrieval_drops_stale_rag_when_web_verifies_override(self) -> None:
        trace_emitter = StreamTraceEmitter(trace_id="tr-test", t_start=0.0, ui_run_mode="standard")
        combined_sources: List[Dict[str, Any]] = []

        class _FakeOrch:
            def __init__(self, **_kw: Any) -> None:
                pass

            def search(self, *_a: Any, **_kw: Any) -> Any:
                return SimpleNamespace(
                    to_legacy_hits=lambda: [{"title": "Yangilik 2026", "url": "https://example.com", "source": "example.com"}],
                    web_context="<web_context>\n[1] 2026 fakt\n</web_context>",
                    warning=None,
                    verification={"verified": True, "trust_level": "web", "drop_stale_rag": True, "verification_note": "[Tekshirildi]"},
                )

        gen = run_grounding_retrieval_stage(
            route_decision=SimpleNamespace(mode="knowledge_rag", knowledge_lane="general_rag", rag_target="general", tech_categories=()),
            turn_signals=SimpleNamespace(),
            nlp={"intent": "question"},
            query_for_model="2026 chempion kim?",
            effective_web_search_query="2026 chempion",
            dynamic_grounding_suffix="",
            combined_sources=combined_sources,
            active_runtime_settings={"web_search_enabled": True},
            req_use_rag=False,
            req_ephemeral_search=False,
            req_continue_last=False,
            should_query_rag=True,
            is_followup_search_req=False,
            is_davom_et_msg=False,
            is_tiny_greeting_early=False,
            is_pure_coding_puzzle=False,
            effective_workspace_active=False,
            is_webapp_req=False,
            is_host_repo_req_early=False,
            is_memory_recall_query=False,
            is_meta_self_q=False,
            chat_run_mode="standard",
            session_id="s-1",
            runtime=_FakeRuntime(),
            my_session_req_id="req-1",
            my_stop_epoch=0,
            fast_rag_max_docs=2,
            fast_rag_max_chars=1200,
            max_tech_rag_docs=3,
            max_rag_docs=4,
            max_tech_rag_chars=1600,
            max_factual_rag_chars=1800,
            max_rag_context_chars=2400,
            default_web_timeout_sec=3.5,
            fast_web_timeout_sec=2.0,
            empty_web_search_web_context="<web_context>EMPTY</web_context>",
            trace_emitter=trace_emitter,
            enrich_sse_event_fn=lambda p: p,
            retrieve_hybrid_knowledge_fn=lambda *_a, **_kw: [{"title": "Old Doc", "category": "Tarix", "content": "eski"}],
            filter_and_pack_rag_results_fn=lambda hits, **_kw: (hits, "Old Doc content"),
            plan_web_search_fn=lambda *_a, **_kw: SimpleNamespace(should_run_live_web=True, reason="fresh", emit_empty_web_guard=False),
            live_web_search_fn=lambda *_a, **_kw: {},
            ephemeral_deep_web_search_fn=lambda *_a, **_kw: {},
            verify_grounding_fn=lambda *_a, **_kw: {},
            format_web_context_block_fn=lambda *_a, **_kw: "",
            search_orchestrator_cls=_FakeOrch,
            wikidata_provider=None,
            default_wikidata_provider=None,
            openalex_provider=None,
            default_openalex_provider=None,
            mdn_provider=None,
            default_mdn_provider=None,
            is_live_web_real=False,
            get_session_topic_digests_fn=lambda *_a, **_kw: "",
            normalize_web_timeout_sec_fn=lambda v: float(v),
            needs_wiki_tables_fn=lambda _q: False,
            needs_deep_wiki_sections_fn=lambda _q: False,
        )
        events, res = _drain(gen)
        self.assertIsInstance(res, GroundingRetrievalResult)
        self.assertEqual(combined_sources, [])
        self.assertEqual(res.context_grounding_parts, [])
        self.assertIn("<web_context>", res.dynamic_grounding_suffix)
        self.assertIn("[Tekshirildi]", res.dynamic_grounding_suffix)
        self.assertNotIn("<context>", res.dynamic_grounding_suffix)
        self.assertTrue(any(e.get("type") == "ephemeral_search_info" for e in events))

    def test_preflight_and_ocr_diagnostics_emit_events_and_error_window(self) -> None:
        ws_files = {
            "index.html": "<button id='go'>Go</button>",
            "main.py": "def ok():\n    x = (\n",
            "config.json": "{bad json",
        }
        gen = build_preflight_and_workspace_grounding(
            dynamic_grounding_suffix="",
            req_continue_last=False,
            req_images=None,
            req_image_base64="data:image/png;base64,AAAA",
            req_terminal_context="main.py:2 SyntaxError\ntuzat buni iltimos",
            req_project_title="Test App",
            req_workspace_files=ws_files,
            req_active_file="main.py",
            code_trace_note="",
            combined_runtime_errors=[],
            preview_dom_report_clean="",
            chat_profile="coding_or_project",
            route_mode="workspace_edit",
            effective_workspace_active=True,
            is_short_snippet_req=False,
            is_standalone_js_problem=False,
            is_davom_et_msg=False,
            active_proj={"title": "Test App", "files": ws_files},
            q_low="tuzat buni iltimos",
            query_for_model="tuzat buni iltimos",
            nlp={},
            context_grounding_parts=[],
            max_ocr_chat_images=2,
            extract_text_from_base64_fn=lambda b64, filename="", mode="auto": {"filename": filename, "ok": True, "line_count": 1, "avg_confidence": 0.99, "text": "OCR OK"},
            format_ocr_results_for_prompt_fn=lambda _res: "<ocr>OCR OK</ocr>",
            inspect_js_code_patterns_fn=lambda _body: {"hazards": []},
            validate_html_onclick_and_js_fn=lambda _files: {},
            validate_html_js_dom_sync_fn=lambda _files: {"ok": True, "missing_ids": []},
            build_selective_workspace_context_fn=lambda *_a, **_kw: "\n[WS CONTEXT]",
            classify_rag_domain_fn=lambda _q: ("general", ()),
            retrieve_hybrid_knowledge_fn=lambda *_a, **_kw: [],
            filter_and_pack_rag_results_fn=lambda hits, **_kw: (hits, ""),
        )
        events, pf_res = _drain(gen)
        suffix = pf_res.dynamic_grounding_suffix
        self.assertIn("main.py:2", pf_res.term_ctx)
        self.assertIn("main.py", pf_res.preflight_live_ws_map)
        self.assertEqual(pf_res.preview_err_list, [])
        self.assertTrue(any(e.get("type") == "ocr_info" for e in events))
        self.assertIn("<ocr>OCR OK</ocr>", suffix)
        self.assertIn("[WS CONTEXT]", suffix)
        self.assertIn("[OLDINDAN ANIQLANGAN XATOLAR", suffix)
        self.assertIn("[Python] SyntaxError", suffix)
        self.assertIn("[JSON]", suffix)


if __name__ == "__main__":
    unittest.main()
