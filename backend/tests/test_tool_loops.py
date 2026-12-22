"""Unit tests for `phase3_tool_loop.py` and `model_web_loop.py`."""

import json
import os
import sys
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from model_web_loop import ModelWebLoopResult, run_model_web_search_loop
from phase3_tool_loop import (
    Phase3LoopResult,
    resolve_phase3_target_scope,
    run_phase3_readonly_tool_loop,
)
import pipeline_router as pr
from react_agent import (
    extract_model_knowledge_tool_calls,
    extract_model_web_search_queries,
    strip_tool_call_tags,
)


def _parse_sse_events(chunks: List[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for raw in chunks:
        for line in raw.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


class _DummyCancelled(Exception):
    pass


class _DummyRuntime:
    pending_kv_reset = False

    def is_cancelled(self, *_args: Any, **_kwargs: Any) -> bool:
        return False

    def count_prompt_tokens(self, text: str) -> int:
        return max(1, len(text or "") // 4)


class TestPhase3ToolLoop(unittest.TestCase):
    def test_resolve_phase3_target_scope_rules(self):
        base_kwargs = dict(
            phase3_step_cap=3,
            continue_last=False,
            is_davom_et_msg=False,
            is_tiny_greeting=False,
            is_underspecified_clarify=False,
            is_host_repo_req_early=False,
            effective_workspace_active=False,
            route_mode="simple_chat",
            has_nonempty_workspace_files=False,
            has_active_project=False,
            has_preview_errors=False,
            is_ephemeral_session=False,
            is_webapp_req=False,
            has_older_evicted_history=False,
            is_memory_recall_query=False,
            is_ordinal_memory_recall=False,
            scope_host_repo="host_repo",
            scope_virtual="workspace_read",
            scope_chat_memory="chat_memory",
        )
        self.assertIsNone(resolve_phase3_target_scope(**{**base_kwargs, "phase3_step_cap": 0}))
        self.assertIsNone(resolve_phase3_target_scope(**{**base_kwargs, "continue_last": True, "is_host_repo_req_early": True}))
        self.assertIsNone(resolve_phase3_target_scope(**{**base_kwargs, "is_tiny_greeting": True, "is_host_repo_req_early": True}))

        self.assertEqual(
            resolve_phase3_target_scope(**{**base_kwargs, "is_host_repo_req_early": True}),
            "host_repo",
        )
        self.assertEqual(
            resolve_phase3_target_scope(
                **{
                    **base_kwargs,
                    "effective_workspace_active": True,
                    "route_mode": "workspace_read",
                    "has_nonempty_workspace_files": True,
                }
            ),
            "workspace_read",
        )
        self.assertEqual(
            resolve_phase3_target_scope(
                **{
                    **base_kwargs,
                    "has_older_evicted_history": True,
                    "is_memory_recall_query": True,
                }
            ),
            "chat_memory",
        )
        self.assertIsNone(
            resolve_phase3_target_scope(
                **{
                    **base_kwargs,
                    "has_older_evicted_history": True,
                    "is_memory_recall_query": True,
                    "is_ordinal_memory_recall": True,
                }
            )
        )

    def test_host_repo_without_grant_requests_approval_without_reading(self):
        class _DenyPerm:
            def has_host_repo_read_grant(self, _sid: str) -> bool:
                return False

            def request_host_repo_read_approval(self, session_id: str, reason: str) -> Dict[str, Any]:
                return {
                    "approval": {
                        "approval_id": "apr-1",
                        "scope": "host_repo",
                        "tool_name": "host_repo_read",
                        "reason": reason,
                        "session_id": session_id,
                    }
                }

        def _never_called(*_a: Any, **_kw: Any):
            raise AssertionError("Must not invoke host toolset or react loop when permission is missing")

        state = Phase3LoopResult()
        acc: List[str] = []
        raw_acc: List[str] = []
        flushed: List[bool] = []
        events = _parse_sse_events(
            list(
                run_phase3_readonly_tool_loop(
                    state=state,
                    target_scope="host_repo",
                    phase3_mode_for_cap="standard",
                    phase3_step_cap=3,
                    messages=[{"role": "user", "content": "app.py ni ko'r"}],
                    accumulated_text=acc,
                    raw_accumulated_text=raw_acc,
                    session_id="sess-1",
                    active_project_id=None,
                    my_session_req_id=1,
                    my_stop_epoch=0,
                    t_start=0.0,
                    estimated_prompt_tokens=100,
                    available_ctx_tokens=3000,
                    budget_info={},
                    query_for_model="app.py ni ko'r",
                    is_project_linked_chat=False,
                    ctx_size=4096,
                    min_gen_reserve_tokens=768,
                    max_active_history=12,
                    max_tokens_budget=1024,
                    model_name="Qwen3.5-2B",
                    llm=SimpleNamespace(),
                    runtime=_DummyRuntime(),
                    gen_temp=0.4,
                    gen_top_p=0.9,
                    gen_min_p=0.05,
                    gen_top_k=20,
                    gen_repeat=1.08,
                    repeat_last_n=64,
                    gen_presence=0.0,
                    gen_frequency=0.0,
                    stop_sequences=["<|im_end|>"],
                    cancel_criteria=None,
                    qwen3_no_think_prefix="<think>\n\n</think>\n\n",
                    preflight_live_ws_map=None,
                    active_proj=None,
                    req_workspace_files=None,
                    preview_err_list=[],
                    permission_manager=_DenyPerm(),
                    scope_host_repo="host_repo",
                    scope_virtual="workspace_read",
                    scope_chat_memory="chat_memory",
                    host_repo_toolset_cls=_never_called,
                    chat_history_toolset_cls=_never_called,
                    agent_toolset_cls=_never_called,
                    workspace_sandbox_cls=_never_called,
                    eval_cancelled_exc=_DummyCancelled,
                    search_authorized_chat_history_fn=_never_called,
                    create_completion_safe_fn=_never_called,
                    sanitize_uzbek_stream_token_fn=lambda s: s,
                    enforce_budget_fn=lambda msgs, **_kw: {"messages": msgs},
                    make_raw_chatml_fn=lambda _m, p: p,
                    run_react_agent_loop_fn=_never_called,
                    enrich_sse_fn=lambda ev: ev,
                    trace_ms_fn=lambda: 10,
                    trace_sse_fn=lambda name, **kw: f"data: {json.dumps({'type': 'trace', 'event': name, **kw})}\n\n",
                    open_trace_stage_fn=lambda st, **kw: f"data: {json.dumps({'type': 'trace_open', 'stage': st, **kw})}\n\n",
                    close_trace_stage_fn=lambda st: f"data: {json.dumps({'type': 'trace_close', 'stage': st})}\n\n",
                    make_status_stage_fn=lambda st, detail="": f"data: {json.dumps({'type': 'status', 'stage': st, 'detail': detail})}\n\n",
                    flush_assistant_draft_fn=lambda force=False: flushed.append(bool(force)),
                )
            )
        )
        self.assertTrue(state.ran_loop)
        self.assertEqual(state.finish_reason, "stop")
        self.assertEqual(flushed, [True])
        self.assertEqual(events[0]["type"], "permission_required")
        self.assertEqual(events[0]["approval"]["approval_id"], "apr-1")
        self.assertEqual(events[1]["event"], "agent_permission_required")
        self.assertEqual(events[2]["type"], "token")
        self.assertIn("ruxsat talab qilinadi", acc[0].lower())

    def test_virtual_workspace_loop_streams_steps_and_tokens(self):
        class _SandboxStub:
            def __init__(self, *_a: Any, **_kw: Any):
                pass

        class _ToolsetStub:
            def __init__(self, *_a: Any, **_kw: Any):
                pass

        def _fake_react_loop(**_kw: Any):
            yield {"type": "agent_step", "step": 1, "tool": "read_file", "status": "running", "args_preview": "app.js"}
            yield {"type": "agent_step", "step": 1, "tool": "read_file", "status": "done", "ok": True, "duration_ms": 12, "output": "ok"}
            yield {"type": "token", "text": "app.js tekshirildi."}
            return {"finish_reason": "stop", "mutated_paths": []}

        state = Phase3LoopResult()
        acc: List[str] = []
        raw_acc: List[str] = []
        events = _parse_sse_events(
            list(
                run_phase3_readonly_tool_loop(
                    state=state,
                    target_scope="workspace_read",
                    phase3_mode_for_cap="standard",
                    phase3_step_cap=3,
                    messages=[{"role": "user", "content": "app.js da xato bormi?"}],
                    accumulated_text=acc,
                    raw_accumulated_text=raw_acc,
                    session_id="sess-ws",
                    active_project_id=None,
                    my_session_req_id=1,
                    my_stop_epoch=0,
                    t_start=0.0,
                    estimated_prompt_tokens=150,
                    available_ctx_tokens=3000,
                    budget_info={"compacted": False},
                    query_for_model="app.js da xato bormi?",
                    is_project_linked_chat=False,
                    ctx_size=4096,
                    min_gen_reserve_tokens=768,
                    max_active_history=12,
                    max_tokens_budget=1024,
                    model_name="Qwen3.5-2B",
                    llm=SimpleNamespace(),
                    runtime=_DummyRuntime(),
                    gen_temp=0.4,
                    gen_top_p=0.9,
                    gen_min_p=0.05,
                    gen_top_k=20,
                    gen_repeat=1.08,
                    repeat_last_n=64,
                    gen_presence=0.0,
                    gen_frequency=0.0,
                    stop_sequences=["<|im_end|>"],
                    cancel_criteria=None,
                    qwen3_no_think_prefix="<think>\n\n</think>\n\n",
                    preflight_live_ws_map={"app.js": "console.log(1);"},
                    active_proj=None,
                    req_workspace_files=None,
                    preview_err_list=[],
                    permission_manager=SimpleNamespace(),
                    scope_host_repo="host_repo",
                    scope_virtual="workspace_read",
                    scope_chat_memory="chat_memory",
                    host_repo_toolset_cls=_ToolsetStub,
                    chat_history_toolset_cls=_ToolsetStub,
                    agent_toolset_cls=_ToolsetStub,
                    workspace_sandbox_cls=_SandboxStub,
                    eval_cancelled_exc=_DummyCancelled,
                    search_authorized_chat_history_fn=lambda **_kw: {"matches": []},
                    create_completion_safe_fn=lambda *_a, **_kw: iter(()),
                    sanitize_uzbek_stream_token_fn=lambda s: s,
                    enforce_budget_fn=lambda msgs, **_kw: {"messages": msgs},
                    make_raw_chatml_fn=lambda _m, p: p,
                    run_react_agent_loop_fn=_fake_react_loop,
                    enrich_sse_fn=lambda ev: ev,
                    trace_ms_fn=lambda: 20,
                    trace_sse_fn=lambda name, **kw: f"data: {json.dumps({'type': 'trace', 'event': name, **kw})}\n\n",
                    open_trace_stage_fn=lambda st, **kw: f"data: {json.dumps({'type': 'trace_open', 'stage': st, **kw})}\n\n",
                    close_trace_stage_fn=lambda st: f"data: {json.dumps({'type': 'trace_close', 'stage': st})}\n\n",
                    make_status_stage_fn=lambda st, detail="": f"data: {json.dumps({'type': 'status', 'stage': st, 'detail': detail})}\n\n",
                    flush_assistant_draft_fn=lambda force=False: None,
                )
            )
        )
        self.assertTrue(state.ran_loop)
        self.assertEqual(state.finish_reason, "stop")
        self.assertEqual(state.mutated_paths, [])
        self.assertEqual("".join(acc), "app.js tekshirildi.")
        trace_names = [e["event"] for e in events if e.get("type") == "trace"]
        self.assertIn("agent_llm_started", trace_names)
        self.assertIn("agent_tool_call", trace_names)
        self.assertIn("agent_tool_result", trace_names)
        self.assertIn("agent_llm_completed", trace_names)


class TestModelWebSearchLoop(unittest.TestCase):
    def _run_loop(self, *, chat_run_mode: str, effective_thinking: bool, duplicate_only: bool = False):
        orchestrator_calls: List[str] = []
        stream_phases: List[bool] = []
        acc = [""]
        raw_acc = ['<tool_call>{"name": "web_search", "arguments": {"query": "Javohir Sindarov kimni yutdi"}}</tool_call>']

        class _OrchRes:
            def to_legacy_hits(self) -> List[Dict[str, Any]]:
                return [
                    {
                        "title": "Javokhir Sindarov",
                        "url": "https://uz.wikipedia.org/wiki/Javohir_Sindarov",
                        "source": "uz.wikipedia.org",
                        "snippet": "2026-yil 10-dekabrda Gukesh Dommarajuni mag'lub etdi.",
                    }
                ]

        class _OrchStub:
            def search(self, query: str, **_kw: Any) -> _OrchRes:
                orchestrator_calls.append(query)
                return _OrchRes()

        def _fake_stream_phase(_prompt: str, _budget: int, _temp: float, _rep: float, _stops: List[str], *, strip_think_tags: bool, in_think_phase: bool):
            stream_phases.append(in_think_phase)
            if in_think_phase:
                acc.append("Gukeshni eslab ko'raman")
            else:
                acc.append("2026-yilda Gukesh Dommarajuni yutdi.")
            yield f"data: {json.dumps({'type': 'token', 'text': acc[-1]})}\n\n"

        state = ModelWebLoopResult(
            messages=[{"role": "user", "content": "javohir sindarov kimni yutdi"}],
            final_finish_reason="stop",
        )
        raw_chunks = list(
            run_model_web_search_loop(
                state=state,
                accumulated_text=acc,
                raw_accumulated_text=raw_acc,
                ephemeral_search_hits=[],
                combined_sources=[],
                effective_web_search_query=("Javohir Sindarov kimni yutdi" if duplicate_only else ""),
                should_run_live_web=duplicate_only,
                query_for_model="javohir sindarov kimni yutdi",
                effective_sys_prompt="You are helpful.",
                cleaned_history=[],
                is_project_linked_chat=False,
                session_id="sess-ws-1",
                my_session_req_id=1,
                my_stop_epoch=0,
                runtime=_DummyRuntime(),
                web_timeout_sec=5.0,
                search_orchestrator=_OrchStub(),
                knowledge_lane="general_rag",
                ctx_size=4096,
                min_gen_reserve_tokens=768,
                max_active_history=12,
                effective_thinking=effective_thinking,
                chat_run_mode=chat_run_mode,
                max_think_tokens=512,
                gen_temp=0.4,
                gen_repeat_penalty=1.08,
                gen_repeat=1.08,
                default_budget=1024,
                stop_sequences=["<|im_end|>"],
                qwen3_no_think_prefix="<think>\n\n</think>\n\n",
                empty_web_context="[NO_RESULTS]",
                extract_queries_fn=extract_model_web_search_queries,
                strip_tool_calls_fn=strip_tool_call_tags,
                canonicalize_url_fn=lambda u: u.strip().lower(),
                verify_sources_fn=lambda _q, _rag, hits, **_kw: {"verified": bool(hits), "trust_level": "web"},
                pack_hits_fn=lambda _q, hits, **_kw: "\n".join(str(h.get("snippet") or "") for h in hits),
                enforce_budget_fn=lambda msgs, **_kw: {"messages": msgs},
                enrich_sse_fn=lambda ev: ev,
                trace_sse_fn=lambda name, **kw: f"data: {json.dumps({'type': 'trace', 'event': name, **kw})}\n\n",
                make_status_stage_fn=lambda st, detail="": f"data: {json.dumps({'type': 'status', 'stage': st, 'detail': detail})}\n\n",
                clear_assistant_drafts_fn=lambda: None,
                make_raw_chatml_fn=lambda _m, p: p,
                run_stream_phase_fn=_fake_stream_phase,
            )
        )
        return state, acc, orchestrator_calls, stream_phases, _parse_sse_events(raw_chunks)

    def test_standard_mode_skips_redundant_pass2_think(self):
        state, acc, orch_calls, stream_phases, events = self._run_loop(
            chat_run_mode="standard",
            effective_thinking=True,
        )
        self.assertEqual(orch_calls, ["Javohir Sindarov kimni yutdi"])
        self.assertEqual(stream_phases, [False])
        self.assertEqual(state.ran_rounds, 1)
        self.assertIn("Gukesh Dommarajuni", "".join(acc))
        tool_res_events = [e for e in events if e.get("type") == "trace" and e.get("event") == "agent_tool_result"]
        self.assertEqual(len(tool_res_events), 1)
        self.assertTrue(tool_res_events[0]["ok"])

    def test_think_mode_keeps_pass2_think_phase(self):
        state, acc, orch_calls, stream_phases, _events = self._run_loop(
            chat_run_mode="think",
            effective_thinking=True,
        )
        self.assertEqual(orch_calls, ["Javohir Sindarov kimni yutdi"])
        self.assertEqual(stream_phases, [True, False])
        self.assertIn("<think>", "".join(acc))
        self.assertIn("Gukesh Dommarajuni", "".join(acc))

    def test_duplicate_query_breaks_after_single_forced_pass(self):
        state, acc, orch_calls, stream_phases, _events = self._run_loop(
            chat_run_mode="standard",
            effective_thinking=False,
            duplicate_only=True,
        )
        self.assertEqual(orch_calls, [])
        self.assertEqual(state.ran_rounds, 1)
        self.assertEqual(stream_phases, [False])
        self.assertTrue(any("allaqachon bajarilgan" in m["content"] for m in state.messages if m["role"] == "user"))
        self.assertIn("Gukesh Dommarajuni", "".join(acc))


class TestHybridSearchToolLoop(unittest.TestCase):
    def test_extract_model_knowledge_tool_calls_supports_rag_and_web_aliases(self):
        raw = (
            '<tool_call>{"name": "kb_search", "arguments": {"query": "FastAPI lifespan"}}</tool_call>\n'
            '<tool_call>{"name": "rag_search", "arguments": {"query": "FastAPI lifespan"}}</tool_call>\n'
            '<tool_call>{"name": "web_search", "arguments": {"query": "FastAPI lifespan"}}</tool_call>'
        )
        calls = extract_model_knowledge_tool_calls(raw, max_calls=4)
        # Same query across rag_search & web_search is distinct per tool; kb_search alias deduplicates cleanly
        self.assertEqual(
            calls,
            [
                {"tool": "rag_search", "query": "FastAPI lifespan"},
                {"tool": "web_search", "query": "FastAPI lifespan"},
            ],
        )

    def test_build_model_search_tool_hint_modes_and_2b_discipline(self):
        # Web on + preturn RAG already ran and returned 0 hits -> keep crisp web-only hint
        self.assertEqual(
            pr.build_model_search_tool_hint(
                allow_web=True,
                allow_rag=True,
                preturn_rag_ran=True,
                has_rag_hits=False,
                has_strong_verified_web=False,
            ),
            pr.MODEL_WEB_SEARCH_TOOL_HINT,
        )
        # Web on + preturn RAG was skipped -> expose hybrid hint (rag_search + web_search)
        self.assertEqual(
            pr.build_model_search_tool_hint(
                allow_web=True,
                allow_rag=True,
                preturn_rag_ran=False,
                has_rag_hits=False,
                has_strong_verified_web=False,
            ),
            pr.MODEL_HYBRID_SEARCH_TOOL_HINT,
        )
        # Web disabled -> expose offline rag_search hint cleanly
        self.assertEqual(
            pr.build_model_search_tool_hint(
                allow_web=False,
                allow_rag=True,
                preturn_rag_ran=False,
                has_rag_hits=False,
                has_strong_verified_web=False,
            ),
            pr.MODEL_RAG_SEARCH_TOOL_HINT,
        )
        # Fast mode / tiny greeting -> rag_search tool stays off
        self.assertFalse(
            pr.should_enable_model_rag_search_tool(
                chat_run_mode="fast",
                is_webapp_req=False,
                is_project_code_task=False,
                is_continue_last=False,
                is_davom_et_msg=False,
                is_tiny_greeting=False,
                is_meta_self_q=False,
                is_direct_conv_q=False,
                is_memory_recall_query=False,
                is_followup_search_req=False,
            )
        )

    def test_model_rag_search_tool_executes_without_web_orchestrator(self):
        rag_calls: List[str] = []
        web_calls: List[str] = []
        combined_sources: List[Dict[str, Any]] = []
        acc = [""]
        raw_acc = ['<tool_call>{"name": "rag_search", "arguments": {"query": "FastAPI Lifespan"}}</tool_call>']

        def _fake_rag_fn(q: str) -> Dict[str, Any]:
            rag_calls.append(q)
            return {
                "hits": [{"title": "FastAPI Lifespan", "source": "tech_docs_fts", "content": "@asynccontextmanager lifespan"}],
                "context_block": "<context>\n[1] FastAPI Lifespan: @asynccontextmanager\n</context>",
            }

        class _FailIfWebOrch:
            def search(self, q: str, **_kw: Any):
                web_calls.append(q)
                raise AssertionError("Web orchestrator must not run for rag_search")

        def _fake_stream_phase(_prompt: str, _budget: int, _temp: float, _rep: float, _stops: List[str], *, strip_think_tags: bool, in_think_phase: bool):
            acc.append("FastAPI da lifespan asynccontextmanager bilan yoziladi.")
            yield f"data: {json.dumps({'type': 'token', 'text': acc[-1]})}\n\n"

        state = ModelWebLoopResult(
            messages=[{"role": "user", "content": "FastAPI startup o'rniga nima ishlatiladi?"}],
            final_finish_reason="stop",
        )
        events = _parse_sse_events(
            list(
                run_model_web_search_loop(
                    state=state,
                    accumulated_text=acc,
                    raw_accumulated_text=raw_acc,
                    ephemeral_search_hits=[],
                    combined_sources=combined_sources,
                    effective_web_search_query="",
                    should_run_live_web=False,
                    query_for_model="FastAPI startup o'rniga nima ishlatiladi?",
                    effective_sys_prompt="You are helpful.",
                    cleaned_history=[],
                    is_project_linked_chat=False,
                    session_id="sess-rag-1",
                    my_session_req_id=1,
                    my_stop_epoch=0,
                    runtime=_DummyRuntime(),
                    web_timeout_sec=5.0,
                    search_orchestrator=_FailIfWebOrch(),
                    knowledge_lane="direct_llm",
                    ctx_size=4096,
                    min_gen_reserve_tokens=768,
                    max_active_history=12,
                    effective_thinking=True,
                    chat_run_mode="standard",
                    max_think_tokens=512,
                    gen_temp=0.4,
                    gen_repeat_penalty=1.08,
                    gen_repeat=1.08,
                    default_budget=1024,
                    stop_sequences=["<|im_end|>"],
                    qwen3_no_think_prefix="<think>\n\n</think>\n\n",
                    empty_web_context="[NO_RESULTS]",
                    extract_queries_fn=extract_model_web_search_queries,
                    strip_tool_calls_fn=strip_tool_call_tags,
                    canonicalize_url_fn=lambda u: u.strip().lower(),
                    verify_sources_fn=lambda *_a, **_kw: {"verified": True},
                    pack_hits_fn=lambda *_a, **_kw: "",
                    enforce_budget_fn=lambda msgs, **_kw: {"messages": msgs},
                    enrich_sse_fn=lambda ev: ev,
                    trace_sse_fn=lambda name, **kw: f"data: {json.dumps({'type': 'trace', 'event': name, **kw})}\n\n",
                    make_status_stage_fn=lambda st, detail="": f"data: {json.dumps({'type': 'status', 'stage': st, 'detail': detail})}\n\n",
                    clear_assistant_drafts_fn=lambda: None,
                    make_raw_chatml_fn=lambda _m, p: p,
                    run_stream_phase_fn=_fake_stream_phase,
                    extract_tool_calls_fn=extract_model_knowledge_tool_calls,
                    rag_search_fn=_fake_rag_fn,
                    allow_web_search=False,
                    allow_rag_search=True,
                )
            )
        )
        self.assertEqual(rag_calls, ["FastAPI Lifespan"])
        self.assertEqual(web_calls, [])
        self.assertEqual(len(combined_sources), 1)
        self.assertTrue(any(e.get("type") == "fts_info" for e in events))
        self.assertTrue(any(e.get("event") == "agent_tool_call" and e.get("tool") == "rag_search" for e in events))
        self.assertTrue(any('<tool_response name="rag_search">' in m["content"] for m in state.messages if m["role"] == "user"))
        self.assertIn("asynccontextmanager", "".join(acc))


if __name__ == "__main__":
    unittest.main()
