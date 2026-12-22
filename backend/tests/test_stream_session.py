"""Unit tests for `stream_session.py` (StreamTraceEmitter, StreamReplyPersister, run_stream_phase_loop)."""

import json
import os
import sys
import time
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from stream_session import (
    StreamPhaseState,
    StreamReplyPersister,
    StreamTraceEmitter,
    run_stream_phase_loop,
)


def _parse_sse(chunks: List[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for raw in chunks:
        for line in raw.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


class TestStreamTraceEmitter(unittest.TestCase):
    def test_stage_lifecycle_and_status_stage(self):
        emitter = StreamTraceEmitter(trace_id="tr-test-1", t_start=0.0, ui_run_mode="standard")
        opened = json.loads(emitter.open_stage("generating", label="Javob", trigger_source="llm")[6:])
        closed = json.loads(emitter.close_stage("generating", detail="ok")[6:])
        failed = json.loads(emitter.fail_stage("saving", error_message="disk full")[6:])
        status = json.loads(emitter.status_stage("reading", detail="3 ta manba")[6:])

        self.assertEqual(opened["type"], "agent_stage_started")
        self.assertEqual(opened["trace_id"], "tr-test-1")
        self.assertEqual(closed["type"], "agent_stage_completed")
        self.assertEqual(closed["stage_id"], "generating")
        self.assertEqual(failed["type"], "agent_stage_failed")
        self.assertEqual(failed["error_message"], "disk full")
        self.assertEqual(status, {"type": "status_stage", "stage": "reading", "mode": "standard", "detail": "3 ta manba"})


class TestStreamReplyPersister(unittest.TestCase):
    def _make_persister(self, *, continue_last: bool = False):
        db: Dict[int, Dict[str, Any]] = {}
        next_id = [10]
        base_records = {"s1": (7, "Oldingi matn")} if continue_last else {}

        def _create(sid: str, role: str, content: str) -> int:
            next_id[0] += 1
            mid = next_id[0]
            db[mid] = {"id": mid, "sid": sid, "role": role, "content": content}
            return mid

        def _update_by_id(mid: int, sid: str, content: str) -> bool:
            if mid in db and db[mid]["sid"] == sid:
                db[mid]["content"] = content
                return True
            if continue_last and sid in base_records and mid == base_records[sid][0]:
                db[mid] = {"id": mid, "sid": sid, "role": "assistant", "content": content}
                return True
            return False

        def _delete(mid: int, sid: str) -> None:
            if mid in db and db[mid]["sid"] == sid:
                del db[mid]

        persister = StreamReplyPersister(
            session_id="s1",
            query="Salom savol",
            should_save_user_msg=not continue_last,
            is_ephemeral_session=False,
            continue_last=continue_last,
            persisted_user_sessions=set(),
            user_msg_ids={},
            sanitize_internal_fn=lambda s: s,
            strip_tool_calls_fn=lambda s: s,
            merge_continuation_fn=lambda a, b: f"{a} {b}".strip(),
            format_error_fn=lambda exc: str(exc),
            get_chat_history_fn=lambda _sid, limit=12: [],
            create_msg_returning_id_fn=_create,
            update_msg_by_id_fn=_update_by_id,
            update_last_assistant_fn=lambda _sid, _c: False,
            delete_msg_by_id_fn=_delete,
            get_last_assistant_record_fn=lambda sid: base_records.get(sid),
            sync_session_memory_fn=lambda *_a: None,
            update_session_memory_structured_fn=lambda *_a: None,
        )
        return persister, db

    def test_draft_throttling_clear_and_cancel_cleanup(self):
        p, db = self._make_persister()
        # <200 chars without force -> skipped
        p.flush_draft(["Qisqa matn"], force=False)
        self.assertEqual(db, {})

        # With force=True -> writes user + assistant draft
        p.flush_draft(["```python\nprint(1)"], force=True)
        self.assertEqual(len(db), 2)
        draft_id = p.draft_msg_ids["s1"]
        self.assertIn("print(1)", db[draft_id]["content"])

        # Cancel persist preserves closed <think>, closes unclosed code fence, and appends notice
        p.persist_reply(["<think>ichki</think>```python\nprint(1)"], was_cancelled=True)
        saved = db[draft_id]["content"]
        self.assertIn("<think>ichki</think>", saved)
        self.assertEqual(saved.count("```"), 2)
        self.assertTrue(saved.endswith("*(To'xtatildi)*"))

        # Empty cancelled reply writes fallback marker
        p2, db2 = self._make_persister()
        p2.persist_reply(["<think>ochiq fikr"], was_cancelled=True)
        self.assertEqual(db2[p2.draft_msg_ids["s1"]]["content"], "*(Javob to'xtatildi)*")

        # Clear drafts deletes tracked draft
        p3, db3 = self._make_persister()
        p3.flush_draft(["Vaqtincha javob"], force=True)
        did = p3.draft_msg_ids["s1"]
        p3.clear_drafts()
        self.assertNotIn(did, db3)

    def test_continue_last_merges_and_resolves_db_id(self):
        p, db = self._make_persister(continue_last=True)
        p.persist_reply(["davomi yakunlandi."], was_cancelled=False)
        self.assertEqual(db[7]["content"], "Oldingi matn davomi yakunlandi.")
        uid, aid = p.resolve_done_db_ids("s1", get_latest_ids_fn=lambda _s: {})
        self.assertIsNone(uid)
        self.assertEqual(aid, 7)


class TestRunStreamPhaseLoop(unittest.TestCase):
    def test_auto_recovery_after_decode_error_resumes_from_partial_output(self):
        class _DummyCancelled(Exception):
            pass

        class _DummyFilter:
            def __init__(self, strip_think: bool = True):
                pass

            def feed(self, s: str) -> str:
                return s

            def flush(self) -> str:
                return ""

        class _DummyTracker:
            mode = None

            def __init__(self, **_kw: Any):
                pass

            def feed(self, _s: str) -> List[Dict[str, Any]]:
                return []

            def flush(self) -> List[Dict[str, Any]]:
                return []

        calls: List[Dict[str, Any]] = []
        recovered: List[bool] = []

        def _fake_completion(_llm: Any, **kwargs: Any):
            calls.append(kwargs)
            if len(calls) == 1:
                def _fail_gen():
                    yield {"choices": [{"text": "Salom ", "finish_reason": None}]}
                    raise RuntimeError("llama_decode failed")
                return _fail_gen()

            def _ok_gen():
                yield {"choices": [{"text": "dunyo!", "finish_reason": "stop"}]}
            return _ok_gen()

        state = StreamPhaseState()
        acc: List[str] = []
        raw_acc: List[str] = []
        rt = SimpleNamespace(is_cancelled=lambda *_a: False, pending_kv_reset=False)
        events = _parse_sse(
            list(
                run_stream_phase_loop(
                    state=state,
                    phase_prompt="PROMPT:",
                    phase_max_tokens=200,
                    phase_temp=0.4,
                    phase_repeat=1.08,
                    phase_stops=["<|im_end|>"],
                    strip_think_tags=True,
                    in_think_phase=False,
                    llm=SimpleNamespace(_requires_eval=False),
                    runtime=rt,
                    session_id="s1",
                    my_session_req_id=1,
                    my_stop_epoch=0,
                    t_start=time.time(),
                    accumulated_text=acc,
                    raw_accumulated_text=raw_acc,
                    chat_run_mode="standard",
                    chat_run_mode_max_think_tokens={"standard": 256},
                    max_think_tokens=256,
                    gen_top_p=0.9,
                    gen_min_p=0.05,
                    gen_top_k=24,
                    repeat_last_n=64,
                    gen_presence=0.0,
                    gen_frequency=0.0,
                    cancel_criteria=None,
                    keepalive_poll_sec=4.0,
                    requested_code_target="chat",
                    has_active_proj=False,
                    has_live_workspace=False,
                    is_webapp_req=False,
                    is_workspace_continue=False,
                    route_mode="simple_chat",
                    continue_last=False,
                    is_davom_et_msg=False,
                    ui_run_mode="standard",
                    tag_filter_cls=_DummyFilter,
                    workspace_tracker_cls=_DummyTracker,
                    eval_cancelled_exc=_DummyCancelled,
                    create_completion_safe_fn=_fake_completion,
                    sanitize_uzbek_stream_token_fn=lambda s: s,
                    has_repetition_loop_window_fn=lambda *_a, **_kw: False,
                    is_llama_decode_error_fn=lambda exc: "llama_decode" in str(exc),
                    recover_llm_kv_fn=lambda _llm: recovered.append(True),
                    enrich_sse_fn=lambda ev: ev,
                    make_status_stage_fn=lambda st, detail="": f"data: {json.dumps({'type': 'status_stage', 'stage': st, 'detail': detail})}\n\n",
                    flush_assistant_draft_fn=lambda force=False: None,
                )
            )
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(recovered, [True])
        self.assertEqual(calls[1]["prompt"], "PROMPT:Salom ")
        self.assertEqual("".join(acc), "Salom dunyo!")
        self.assertEqual(state.finish_reason, "stop")
        self.assertIsNotNone(state.first_token_ts)
        self.assertTrue(any(e.get("type") == "token" for e in events))


if __name__ == "__main__":
    unittest.main()
