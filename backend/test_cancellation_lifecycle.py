import os
import re
import sys
import tempfile
import unittest

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app import LlamaCppRuntime, _LlamaEvalCancelled
from react_agent import AgentToolset, run_react_agent_loop
from sandbox import WorkspaceSandbox


class CancellationLifecycleTests(unittest.TestCase):
    def test_pre_registration_stop_tombstone_prevents_zombie_start(self):
        rt = LlamaCppRuntime()
        # Stop arrives BEFORE chat_stream_completion calls start_session_request
        _, did_cancel = rt.cancel_current(client_request_id="req-early-001")
        self.assertFalse(did_cancel)

        # Now the in-transit request reaches start_session_request
        req_id, epoch = rt.start_session_request("sess-a", client_request_id="req-early-001")
        self.assertTrue(rt.is_cancelled("sess-a", req_id, epoch))

        # A brand-new subsequent request on the same session MUST NOT be cancelled
        next_id, next_epoch = rt.start_session_request("sess-a", client_request_id="req-fresh-002")
        self.assertFalse(rt.is_cancelled("sess-a", next_id, next_epoch))

    def test_scoped_cancel_never_kills_other_or_newer_request(self):
        rt = LlamaCppRuntime()
        id_a, ep_a = rt.start_session_request("sess-a", client_request_id="req-a-1")
        id_b, ep_b = rt.start_session_request("sess-b", client_request_id="req-b-1")

        # Cancel only sess-a
        _, did_cancel = rt.cancel_current(client_request_id="req-a-1")
        self.assertTrue(did_cancel)
        self.assertTrue(rt.is_cancelled("sess-a", id_a, ep_a))
        self.assertFalse(rt.is_cancelled("sess-b", id_b, ep_b))

        # Late duplicate stop for already-finished req-a-1 must not kill newer req-a-2
        id_a2, ep_a2 = rt.start_session_request("sess-a", client_request_id="req-a-2")
        _, did_cancel_old = rt.cancel_current(client_request_id="req-a-1")
        self.assertFalse(did_cancel_old)
        self.assertFalse(rt.is_cancelled("sess-a", id_a2, ep_a2))
        self.assertFalse(rt.is_cancelled("sess-b", id_b, ep_b))

    def test_cancel_session_request_targets_exact_pair_only(self):
        rt = LlamaCppRuntime()
        id_1, ep_1 = rt.start_session_request("sess-x", client_request_id=None)
        id_2, ep_2 = rt.start_session_request("sess-x", client_request_id="req-x-2")

        # Cancelling stale id_1 must not affect active id_2
        self.assertFalse(rt.cancel_session_request("sess-x", id_1))
        self.assertFalse(rt.is_cancelled("sess-x", id_2, ep_2))

        # Cancelling active id_2 marks it cancelled cleanly
        self.assertTrue(rt.cancel_session_request("sess-x", id_2))
        self.assertTrue(rt.is_cancelled("sess-x", id_2, ep_2))

    def test_lock_holder_cancellation_detected_for_eval_preemption(self):
        rt = LlamaCppRuntime()
        req_id, epoch = rt.start_session_request("sess-eval", client_request_id="req-eval-1")
        rt.set_lock_holder("sess-eval", req_id, epoch)
        self.assertFalse(rt.is_lock_holder_cancelled())

        # Simulate 64-token chunked prefill & single-token decode wrapper
        processed = []

        def fake_orig_eval(seq):
            processed.append(len(seq))
            if len(processed) == 1:
                rt.cancel_current(client_request_id="req-eval-1")

        def preemptible_eval(tokens_seq):
            if len(tokens_seq) <= 1:
                if rt.is_lock_holder_cancelled():
                    raise _LlamaEvalCancelled("decode preempted")
                fake_orig_eval(tokens_seq)
                return
            tok_list = list(tokens_seq)
            for idx_c in range(0, len(tok_list), 64):
                if rt.is_lock_holder_cancelled():
                    raise _LlamaEvalCancelled("eval preempted")
                fake_orig_eval(tok_list[idx_c : idx_c + 64])

        # 256-token prefill must abort right after the first 64-token slice
        with self.assertRaises(_LlamaEvalCancelled):
            preemptible_eval(list(range(256)))
        self.assertEqual(processed, [64])

        # Single-token decode must also abort immediately once holder is cancelled
        with self.assertRaises(_LlamaEvalCancelled):
            preemptible_eval([42])
        self.assertEqual(processed, [64])
        rt.clear_lock_holder()

    def test_react_agent_aborts_before_tools_persist_and_fallback_text(self):
        tmp_dir = tempfile.mkdtemp(prefix="studio_ephemeral_cancel_")
        try:
            sandbox = WorkspaceSandbox(
                "ephemeral_cancel_test",
                initial_files={"index.html": "<h1>Old</h1>"},
                root_dir_override=tmp_dir,
            )
            toolset = AgentToolset(sandbox, allow_file_mutations=True)
            cancelled = {"flag": False}
            persisted_calls = []

            def fake_llm_generate(_msgs, _max_tok, _temp):
                # Flip cancel right as LLM finishes generating a tool call
                cancelled["flag"] = True
                return (
                    '<tool_call>{"name": "write_or_patch_file", "arguments": {"path": "index.html", "mode": "overwrite", "content": "<h1>Corrupted</h1>"}}</tool_call>',
                    "stop",
                )

            def fake_persist(files_dict):
                persisted_calls.append(dict(files_dict))
                return {"id": 1, "files": files_dict}

            gen = run_react_agent_loop(
                llm_generate_fn=fake_llm_generate,
                base_messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "update index.html"},
                ],
                toolset=toolset,
                user_intent_anchor="update index.html",
                max_steps=3,
                is_cancelled_fn=lambda: cancelled["flag"],
                on_persist_workspace=fake_persist,
            )
            events = list(gen)
            # Zero tool writes, zero DB persists, zero synthetic fallback tokens
            self.assertEqual(persisted_calls, [])
            self.assertEqual(sandbox.files["index.html"], "<h1>Old</h1>")
            token_events = [e for e in events if e.get("type") == "token"]
            self.assertEqual(token_events, [])
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_cancelled_unclosed_think_not_treated_as_visible_reply(self):
        def clean_cancelled_reply(raw: str) -> str:
            visible_without_closed = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE)
            visible_clean = re.sub(r"<think>[\s\S]*$", "", visible_without_closed, flags=re.IGNORECASE).strip()
            if not visible_clean:
                return ""
            if "<think>" in raw.lower() and raw.lower().count("<think>") > raw.lower().count("</think>"):
                return re.sub(r"<think>[\s\S]*$", "", raw, flags=re.IGNORECASE).strip()
            return raw.strip()

        # Interrupted mid-<think> -> must NOT be saved
        self.assertEqual(clean_cancelled_reply("<think>\nFoydalanuvchi savoli tahlil qilinmoqda..."), "")
        # Completed <think> with no visible text yet -> must NOT be saved
        self.assertEqual(clean_cancelled_reply("<think>\nDone thinking</think>\n   "), "")
        # Completed <think> + real partial visible answer -> preserved cleanly
        self.assertEqual(
            clean_cancelled_reply("<think>\nOK</think>\n\nPython — bu yuqori darajadagi til."),
            "<think>\nOK</think>\n\nPython — bu yuqori darajadagi til.",
        )


if __name__ == "__main__":
    unittest.main()
