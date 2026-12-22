import json
import sys
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from workspace_postprocess import (  # noqa: E402
    WorkspacePostprocessResult,
    build_targeted_repair_prompt,
    format_failed_patch_message,
    run_workspace_postprocessing,
    select_source_reply_for_extract,
)


class _DummyCancelled(Exception):
    pass


class _DummyStoppingCriteriaList(list):
    pass


class _FakeRuntime:
    def __init__(self, cancelled: bool = False) -> None:
        self._cancelled = cancelled
        self.inference_lock = threading.Lock()
        self.pending_kv_reset = False
        self.cache_dirty = False
        self.lock_holder = None

    def is_cancelled(self, *_args: Any, **_kwargs: Any) -> bool:
        return self._cancelled

    def count_prompt_tokens(self, text: str) -> int:
        return max(1, len(text or "") // 4)

    def set_lock_holder(self, session_id: str, req_id: str, epoch: int) -> None:
        self.lock_holder = (session_id, req_id, epoch)

    def clear_lock_holder(self) -> None:
        self.lock_holder = None


def _parse_sse_events(chunks: List[str]) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for raw in chunks:
        if raw.startswith("data: "):
            events.append(json.loads(raw[6:].strip()))
    return events


def _drive_postprocess(**overrides: Any) -> tuple[List[Dict[str, Any]], WorkspacePostprocessResult]:
    defaults: Dict[str, Any] = {
        "accumulated_text": ["Tayyor!"],
        "raw_accumulated_text": [],
        "last_assistant_turn": "",
        "req_continue_last": False,
        "req_workspace_files": None,
        "req_project_title": "Test Loyiha",
        "query_for_model": "tugmani yangila",
        "effective_sys_prompt": "SYS",
        "route_mode": "workspace_edit",
        "ran_phase3_tool_loop": False,
        "was_cancelled_final": False,
        "final_finish_reason": "stop",
        "main_finish_reason": "stop",
        "is_ephemeral_session": False,
        "mutable_active_proj": {
            "id": 7,
            "title": "Test Loyiha",
            "category": "web_app",
            "files": {"index.html": "<h1>Old</h1>"},
            "plan_markdown": "",
        },
        "has_live_workspace": True,
        "is_workspace_continue": False,
        "is_davom_et_msg": False,
        "is_short_snippet_req": False,
        "is_standalone_js_problem": False,
        "is_staged_req": False,
        "is_webapp_req": True,
        "is_project_code_task": True,
        "requested_code_target": "workspace",
        "effective_workspace_active": True,
        "actual_mutated_paths": [],
        "chat_run_mode": "standard",
        "llm": object(),
        "runtime": _FakeRuntime(),
        "session_id": "project_7",
        "my_session_req_id": "req-1",
        "my_stop_epoch": 0,
        "safe_project_ext_pattern": r"(?:html|css|js|ts|py|json)",
        "model_ctx_size": 4096,
        "qwen3_no_think_prefix": "<think>\n\n</think>\n\n",
        "gen_code_repeat_penalty": 1.08,
        "gen_repeat_last_n": 64,
        "llama_eval_cancelled_exc": _DummyCancelled,
        "stopping_criteria_list_cls": _DummyStoppingCriteriaList,
        "merge_continuation_text_fn": lambda a, b: a + b,
        "enrich_sse_event_fn": lambda payload: payload,
        "create_manual_snapshot_fn": lambda pid, files, label="": {"id": 99},
        "user_requested_full_rewrite_fn": lambda q: False,
        "extract_project_files_fn": lambda *a, **kw: {},
        "extract_plan_fn": lambda text: "",
        "merge_project_decision_memory_fn": lambda prev, q: prev,
        "save_project_fn": lambda **kw: {
            "id": kw.get("proj_id") or 7,
            "title": kw.get("title") or "Test Loyiha",
            "category": kw.get("category") or "web_app",
            "files": kw.get("files") or {},
            "plan_markdown": kw.get("plan_markdown") or "",
            "verification": {"diagnostics": []},
        },
        "derive_auto_project_title_fn": lambda: "Auto Loyiha",
        "sync_session_chat_and_memory_fn": lambda old_sid, new_sid: None,
        "enforce_4096_context_budget_fn": lambda msgs, **_kw: {"messages": msgs},
        "make_raw_chatml_fn": lambda msgs, prefix: f"PROMPT:{len(msgs)}:{prefix}",
        "create_completion_safe_fn": lambda *a, **kw: iter(()),
        "claims_unapplied_code_fix_fn": lambda text: False,
    }
    defaults.update(overrides)
    gen = run_workspace_postprocessing(**defaults)
    raw_events: List[str] = []
    try:
        while True:
            raw_events.append(next(gen))
    except StopIteration as stop:
        return _parse_sse_events(raw_events), stop.value


class TestWorkspacePostprocess(unittest.TestCase):
    def test_pure_helpers(self) -> None:
        self.assertEqual(
            select_source_reply_for_extract("clean", "prefix <file path='a.js'>x</file>"),
            "prefix <file path='a.js'>x</file>",
        )
        self.assertEqual(select_source_reply_for_extract("clean", "plain"), "clean")

        names, msg = format_failed_patch_message([{"file": "app.js", "reason": "ambiguous_search"}])
        self.assertEqual(names, "app.js")
        self.assertIn("bir nechta joyga", msg)

        prompt = build_targeted_repair_prompt(
            query_for_model="tugmani tuzat",
            failed_patch_items=[{"file": "app.js", "reason": "mismatch", "snippet": "old()"}],
            blocking_post_errors=[],
            current_ws_files_now={"app.js": "function ok() {}\n"},
        )
        self.assertIn("app.js", prompt)
        self.assertIn("1: function ok() {}", prompt)

    def test_readonly_workspace_blocks_file_writes(self) -> None:
        save_calls: List[Dict[str, Any]] = []
        events, res = _drive_postprocess(
            route_mode="workspace_read",
            accumulated_text=['<file path="index.html"><h1>X</h1></file>'],
            save_project_fn=lambda **kw: save_calls.append(kw) or {},
        )
        self.assertEqual(save_calls, [])
        self.assertFalse(res.did_write_any_ws_change)
        err_steps = [e for e in events if e.get("type") == "agent_step" and e.get("status") == "error"]
        self.assertEqual(len(err_steps), 1)
        self.assertIn("bloklandi", err_steps[0]["output"])

    def test_unsaved_editor_snapshot_failure_is_fail_closed(self) -> None:
        save_calls: List[Dict[str, Any]] = []

        def _extract_changed(*_args: Any, **_kwargs: Any) -> Dict[str, str]:
            return {"index.html": "<h1>Edited By Model</h1>"}

        events, res = _drive_postprocess(
            accumulated_text=['<file path="index.html"><h1>Edited By Model</h1></file>'],
            req_workspace_files={"index.html": "<h1>Unsaved Editor Code</h1>"},
            create_manual_snapshot_fn=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("IO fail")),
            extract_project_files_fn=_extract_changed,
            save_project_fn=lambda **kw: save_calls.append(kw) or {},
            chat_run_mode="fast",
        )
        self.assertEqual(save_calls, [])
        self.assertFalse(res.did_write_any_ws_change)
        self.assertFalse(res.needs_reply_repersist)
        err_steps = [e for e in events if e.get("type") == "agent_step" and e.get("status") == "error"]
        self.assertTrue(any("snapshoti" in e["output"] for e in err_steps))
        tokens = "".join(e.get("text", "") for e in events if e.get("type") == "token")
        self.assertEqual(tokens, "")
        notices = [e for e in events if e.get("type") == "workspace_notice" and e.get("level") == "warning"]
        self.assertTrue(any("bekor qilindi" in n.get("message", "") for n in notices))

    def test_ground_truth_flags_noop_claim_when_nothing_changed(self) -> None:
        events, res = _drive_postprocess(
            accumulated_text=["Kod muvaffaqiyatli yangilandi va saqlandi!"],
            claims_unapplied_code_fix_fn=lambda _txt: True,
            extract_project_files_fn=lambda *_a, **_kw: {},
        )
        self.assertFalse(res.needs_reply_repersist)
        err_steps = [e for e in events if e.get("type") == "agent_step" and e.get("status") == "error"]
        self.assertEqual(len(err_steps), 1)
        self.assertIn("o'zgarish qo'llanmadi", err_steps[0]["output"])
        self.assertEqual(res.final_reply, "Kod muvaffaqiyatli yangilandi va saqlandi!")
        notices = [e for e in events if e.get("type") == "workspace_notice" and e.get("level") == "warning"]
        self.assertTrue(any("o'zgarish qo'llanmadi" in n.get("message", "") for n in notices))

    def test_targeted_self_repair_saves_and_clears_failed_patch(self) -> None:
        saved_versions: List[Dict[str, str]] = []
        extract_calls = {"n": 0}

        def _extract_fn(
            text: str,
            existing: Dict[str, str] | None,
            *,
            patch_report: Dict[str, Any] | None = None,
            **_kw: Any,
        ) -> Dict[str, str]:
            extract_calls["n"] += 1
            if extract_calls["n"] == 1:
                if patch_report is not None:
                    patch_report["failed_patches"] = [
                        {"file": "index.html", "reason": "mismatch", "snippet": "old"}
                    ]
                return {}
            if patch_report is not None:
                patch_report["applied_patches"] = ["index.html"]
            return {"index.html": "<h1>Repaired</h1>"}

        def _save_fn(**kw: Any) -> Dict[str, Any]:
            saved_versions.append(dict(kw.get("files") or {}))
            return {
                "id": kw.get("proj_id") or 7,
                "title": kw.get("title") or "Test Loyiha",
                "category": "web_app",
                "files": dict(kw.get("files") or {}),
                "plan_markdown": "",
                "verification": {"diagnostics": []},
            }

        def _repair_stream(*_args: Any, **_kwargs: Any):
            yield {"choices": [{"delta": {"content": '<file path="index.html"><h1>Repaired</h1></file>'}}]}
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

        events, res = _drive_postprocess(
            accumulated_text=['<file path="index.html">bad patch</file>'],
            extract_project_files_fn=_extract_fn,
            save_project_fn=_save_fn,
            create_completion_safe_fn=_repair_stream,
        )
        self.assertEqual(extract_calls["n"], 2)
        self.assertEqual(saved_versions, [{"index.html": "<h1>Repaired</h1>"}])
        self.assertTrue(res.did_write_any_ws_change)
        self.assertEqual(res.actual_mutated_paths, ["index.html"])
        self.assertEqual(res.ws_patch_report.get("failed_patches"), [])
        self.assertTrue(any(e.get("type") == "project_updated" for e in events))
        self.assertFalse(any(e.get("type") == "agent_step" and e.get("status") == "error" for e in events))


if __name__ == "__main__":
    unittest.main()
