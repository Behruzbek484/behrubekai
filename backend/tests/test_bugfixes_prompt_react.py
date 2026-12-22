import os
import sys
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import agent_tools
import ephemeral_search
import react_agent
import sandbox


class TestPromptAndReactFixes(unittest.TestCase):
    def test_web_search_ephemeral_tool_keyword_arg_no_typeerror(self):
        sb = sandbox.WorkspaceSandbox("test_ws_web_tool_kw", initial_files={})
        tools = agent_tools.AgentToolset(
            sb,
            ephemeral_search_fn=ephemeral_search.ephemeral_web_search,
        )
        with patch.object(
            ephemeral_search,
            "_search_wikipedia_ephemeral",
            return_value=[
                {
                    "title": "Anqara jangi",
                    "snippet": "1402-yil 20-iyulda Amir Temur va Boyazid I o'rtasida bo'lib o'tgan.",
                    "source": "wikipedia-uz",
                    "url": "https://uz.wikipedia.org/wiki/Anqara_jangi",
                }
            ],
        ), patch.object(
            ephemeral_search, "_search_ddg_instant_ephemeral", return_value=[]
        ), patch.object(
            ephemeral_search, "_search_ddg_html_ephemeral", return_value=[]
        ):
            res = tools.web_search_ephemeral("Anqara jangi", limit=2)

        self.assertTrue(res["ok"], f"Expected web_search_ephemeral to succeed: {res}")
        self.assertFalse(res["persisted"])
        self.assertIn("1402-yil", res["output"])

    def test_should_use_react_agent_on_standalone_js_terminal_execution_request(self):
        en_prompt = (
            "Write and execute a JavaScript solution using your terminal/sandbox tool "
            "to compute the EXACT answer. Do NOT approximate or guess."
        )
        self.assertTrue(react_agent.is_ephemeral_code_execution_request(en_prompt))
        self.assertTrue(
            react_agent.should_use_react_agent(
                is_project_code_task=False,
                has_live_workspace=False,
                has_terminal_context=False,
                user_query=en_prompt,
                is_continue_last=False,
                is_standalone_code_problem=True,
            )
        )

        uz_prompt = "JavaScript kodini sandboxda ishga tushirib aniq natijasini chiqarib ber"
        self.assertTrue(react_agent.is_ephemeral_code_execution_request(uz_prompt))
        self.assertTrue(
            react_agent.should_use_react_agent(
                is_project_code_task=False,
                has_live_workspace=False,
                has_terminal_context=False,
                user_query=uz_prompt,
                is_continue_last=False,
                is_standalone_code_problem=True,
            )
        )

        # Normal conceptual question must NOT trigger ephemeral execution mode
        self.assertFalse(react_agent.is_ephemeral_code_execution_request("SQLite haqida nima bilasan?"))

    def test_ephemeral_exec_mode_auto_executes_fenced_js_without_persisting_project(self):
        sb = sandbox.WorkspaceSandbox("test_ws_ephemeral_exec", initial_files={})
        tools = agent_tools.AgentToolset(sb)
        persisted_calls = []

        step_outputs = [
            ("Mana JavaScript yechimi:\n```javascript\nconst ans = 21 * 2;\nconsole.log('EXACT=' + ans);\n```", "stop"),
            ("Sandboxdagi aniq hisob-kitob natijasi: EXACT=42.", "stop"),
        ]
        call_idx = {"i": 0}
        seen_tool_responses = []

        def fake_llm(msgs, max_tok, temp):
            for m in msgs:
                if "<tool_response" in (m.get("content") or ""):
                    seen_tool_responses.append(m["content"])
            idx = call_idx["i"]
            call_idx["i"] += 1
            return step_outputs[min(idx, len(step_outputs) - 1)]

        gen = react_agent.run_react_agent_loop(
            llm_generate_fn=fake_llm,
            base_messages=[
                {"role": "system", "content": "Base prompt"},
                {"role": "user", "content": "Write and execute a JavaScript solution using your terminal/sandbox tool"},
            ],
            toolset=tools,
            user_intent_anchor="Write and execute JS",
            max_steps=4,
            on_persist_workspace=lambda f: persisted_calls.append(f) or {},
            ephemeral_exec_mode=True,
        )
        events = list(gen)

        self.assertEqual(persisted_calls, [], "Standalone ephemeral exec must not create a saved web project")
        self.assertEqual(sb.files, {}, "Sandbox workspace files must remain untouched")
        self.assertTrue(
            any("EXACT=42" in tr for tr in seen_tool_responses),
            f"Expected real JS stdout EXACT=42 in tool response: {seen_tool_responses}",
        )
        token_text = "".join(ev.get("text", "") for ev in events if ev.get("type") == "token")
        self.assertIn("EXACT=42", token_text)

    def test_build_agent_system_prompt_includes_active_tool_override(self):
        prompt = react_agent.build_agent_system_prompt("Base prompt")
        self.assertIn("run_ephemeral_code", prompt)
        self.assertIn("Real sandbox va terminal vositalari FAOL", prompt)

    def test_lossless_speculative_decoding_and_batch_size(self):
        import app as backend_app

        rt = backend_app.LlamaCppRuntime()
        self.assertEqual(rt.active_batch_size, 512)
        self.assertEqual(rt.worker_threads, 3)
        self.assertIsNotNone(rt.prompt_lookup_decoder)

        class _DummyLLM:
            draft_model = None

        rt.llm = _DummyLLM()
        self.assertTrue(rt.set_speculative_decoding(True))
        self.assertIs(rt.llm.draft_model, rt.prompt_lookup_decoder)
        self.assertFalse(rt.set_speculative_decoding(False))
        self.assertIsNone(rt.llm.draft_model)

        # Stuck/orphaned lock holder preemption test ("Tizim band" prevention)
        s1_req, s1_epoch = rt.start_session_request("sess_old", "req_old")
        rt.set_lock_holder("sess_old", s1_req, s1_epoch)
        self.assertFalse(rt.is_lock_holder_cancelled())
        s2_req, s2_epoch = rt.start_session_request("sess_new", "req_new")
        self.assertFalse(rt.is_cancelled("sess_old", s1_req, s1_epoch))
        new_epoch = rt.preempt_other_sessions("sess_new", s2_req)
        self.assertTrue(rt.is_cancelled("sess_old", s1_req, s1_epoch))
        self.assertTrue(rt.is_lock_holder_cancelled(), "Lock holder in eval() must see cancellation immediately")
        rt.set_lock_holder("sess_new", s2_req, new_epoch)
        self.assertFalse(rt.is_lock_holder_cancelled())
        self.assertFalse(rt.is_cancelled("sess_new", s2_req, new_epoch))
        rt.clear_lock_holder()

    def test_terminal_chaining_inline_exec_and_early_write_validation(self):
        sb = sandbox.WorkspaceSandbox(
            "test_ws_term_and_diag",
            initial_files={
                "index.html": '<!doctype html><html><body><button id="realBtn">Click</button><script src="app.js"></script></body></html>',
                "app.js": 'document.getElementById("realBtn").addEventListener("click", () => console.log("ok"));\n',
            },
        )
        # 1. Chained command + inline node -e + status
        chain_res = sb.run_command('node -e "console.log(6 * 7)" && status')
        self.assertTrue(chain_res["ok"], f"Chained command failed: {chain_res}")
        self.assertIn("42", chain_res["output"])
        self.assertIn("xato topilmadi", chain_res["output"])

        # 2. Inline python -c and grep/head/wc
        py_res = sb.run_command('python -c "print(sum([10, 20, 30]))" && grep realBtn app.js && wc -l index.html')
        self.assertTrue(py_res["ok"], f"Python/grep/wc chain failed: {py_res}")
        self.assertIn("60", py_res["output"])
        self.assertIn("app.js:1:", py_res["output"])

        # 3. Write-time CSS/HTML/SQL validation and immediate cross-file DOM warning
        tools = agent_tools.AgentToolset(sb)
        bad_css = tools.write_or_patch_file(
            "styles.css",
            content="body { color: red;\n.card { padding: 8px; }",
        )
        self.assertFalse(bad_css["ok"], "Unclosed CSS brace must be rejected before write")
        self.assertIn("syntax_error", str(bad_css.get("rejected_reason")))

        bad_html = tools.write_or_patch_file(
            "index.html",
            content="<!doctype html><html><body><script>\nconst x = ;\n</script></body></html>",
        )
        self.assertFalse(bad_html["ok"], "Broken inline <script> JS inside HTML must be rejected before write")
        self.assertIn("syntax_error", str(bad_html.get("rejected_reason")))

        bad_sql = tools.write_or_patch_file(
            "query.sql",
            content="SELEC * FORM users;",
        )
        self.assertFalse(bad_sql["ok"], "Invalid SQL syntax must be rejected before write")
        self.assertIn("syntax_error", str(bad_sql.get("rejected_reason")))

        # Cross-file DOM mismatch warning right on write_or_patch_file
        dom_mismatch = tools.write_or_patch_file(
            "app.js",
            content='const el = document.getElementById("ghostMissingId");\nif (el) el.textContent = "hi";\n',
        )
        self.assertTrue(dom_mismatch["ok"], f"Expected write to succeed with DOM warning: {dom_mismatch}")
        self.assertIn("ghostMissingId", dom_mismatch["output"])
        self.assertIn("Oldindan diagnostika", dom_mismatch["output"])

        # 4. Ephemeral web search RAM cache test
        ephemeral_search.clear_ephemeral_search_cache()
        with patch.object(
            ephemeral_search,
            "_search_wikipedia_ephemeral",
            return_value=[
                {
                    "title": "Mirzo Ulug'bek",
                    "snippet": "Temuriylar davlati hukmdori va buyuk astronom.",
                    "source": "wikipedia-uz",
                    "url": "https://uz.wikipedia.org/wiki/Mirzo_Ulug%27bek",
                }
            ],
        ) as mock_wiki, patch.object(
            ephemeral_search, "_search_ddg_instant_ephemeral", return_value=[]
        ), patch.object(
            ephemeral_search, "_search_ddg_html_ephemeral", return_value=[]
        ):
            first = ephemeral_search.ephemeral_web_search("Mirzo Ulug'bek haqida", max_results=2)
            calls_after_first = mock_wiki.call_count
            self.assertGreaterEqual(calls_after_first, 1)
            second = ephemeral_search.ephemeral_web_search("Mirzo Ulug'bek haqida", max_results=2)
            self.assertFalse(first.get("cached_in_ram", False))
            self.assertTrue(second.get("cached_in_ram", False))
            self.assertEqual(mock_wiki.call_count, calls_after_first)


if __name__ == "__main__":
    unittest.main()


