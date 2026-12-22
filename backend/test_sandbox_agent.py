"""
Sandboxed ReAct Agent, WorkspaceSandbox, AgentToolset va RateLimitGuard uchun
tezkor va deterministik unit testlar (haqiqiy kod bazasi ustida).
"""

import os
import shutil
import sys
import unittest

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from sandbox import WorkspaceSandbox, WORKSPACES_ROOT, normalize_sandbox_relpath
from agent_tools import AgentToolset
from react_agent import (
    RateLimitGuard,
    build_agent_system_prompt,
    parse_tool_calls,
    run_react_agent_loop,
)
from code_verifier import diagnose_project_files


class TestWorkspaceSandbox(unittest.TestCase):
    def setUp(self):
        self.ws_key = "unit_test_sandbox_iso"
        self.sandbox = WorkspaceSandbox(
            self.ws_key,
            initial_files={
                "index.html": '<!DOCTYPE html><html><body><div id="app"></div><script src="app.js"></script></body></html>',
                "style.css": "body { color: #111; }",
                "app.js": 'const x = 2 + 2;\nconsole.log("ok", x);\n',
            },
        )

    def tearDown(self):
        if os.path.isdir(self.sandbox.root_dir) and self.sandbox.root_dir.startswith(WORKSPACES_ROOT + os.sep):
            shutil.rmtree(self.sandbox.root_dir, ignore_errors=True)

    def test_blocks_path_traversal_and_host_files(self):
        for bad in ("../app.py", "../../server.ts", "/etc/passwd", ".env", "data.db", "sub/../../secret.py", "app.py"):
            self.assertIsNone(normalize_sandbox_relpath(bad), f"Expected blocked path: {bad}")
            norm, abs_p, err = self.sandbox.resolve_safe_path(bad)
            self.assertIsNone(norm)
            self.assertIsNone(abs_p)
            self.assertIsNotNone(err)

    def test_terminal_blocks_host_escape_and_npm_install(self):
        r_cat = self.sandbox.run_command("cat ../app.py")
        self.assertFalse(r_cat["ok"])
        self.assertIn("Sandbox", r_cat["error"])

        r_npm = self.sandbox.run_command("npm install lodash")
        self.assertFalse(r_npm["ok"])
        self.assertIn("Sandbox", r_npm["error"])

        r_deps = self.sandbox.run_command("deps")
        self.assertTrue(r_deps["ok"])
        # Host IDE paketlari (express, vite, @google/genai) aslo sizib chiqmasligi kerak
        self.assertNotIn("express", r_deps["output"])
        self.assertNotIn("@google/genai", r_deps["output"])

    def test_terminal_executes_sandboxed_node_and_check(self):
        r_node = self.sandbox.run_command("node app.js")
        self.assertTrue(r_node["ok"])
        self.assertIn("ok 4", r_node["output"])

        r_chk = self.sandbox.run_command("check")
        self.assertTrue(r_chk["ok"])
        self.assertEqual(r_chk["diagnostics"], [])


class TestAgentToolsetAndReAct(unittest.TestCase):
    def setUp(self):
        self.ws_key = "unit_test_react_agent"
        self.sandbox = WorkspaceSandbox(
            self.ws_key,
            initial_files={
                "index.html": '<!DOCTYPE html><html><body><h1 id="title">Salom</h1></body></html>',
                "style.css": "body { margin: 0; }",
                "app.js": "<!DOCTYPE html><html><body>Misplaced HTML inside JS</body></html>",
            },
        )
        self.toolset = AgentToolset(self.sandbox)

    def tearDown(self):
        if os.path.isdir(self.sandbox.root_dir) and self.sandbox.root_dir.startswith(WORKSPACES_ROOT + os.sep):
            shutil.rmtree(self.sandbox.root_dir, ignore_errors=True)

    def test_rejects_noop_and_cross_language_write(self):
        # No-op write
        r_noop = self.toolset.write_or_patch_file("style.css", mode="write", content="body { margin: 0; }")
        self.assertFalse(r_noop["ok"])
        self.assertEqual(r_noop["rejected_reason"], "no_op")

        # No-op patch
        r_noop_p = self.toolset.write_or_patch_file("style.css", mode="patch", search="margin: 0;", replace="margin: 0;")
        self.assertFalse(r_noop_p["ok"])
        self.assertEqual(r_noop_p["rejected_reason"], "no_op")

        # Unmatched patch returns actionable error
        r_miss = self.toolset.write_or_patch_file("style.css", mode="patch", search="nonexistent()", replace="x()")
        self.assertFalse(r_miss["ok"])
        self.assertEqual(r_miss["rejected_reason"], "search_not_found")

        # Cross-language HTML inside JS rejected
        r_lang = self.toolset.write_or_patch_file(
            "app.js",
            mode="write",
            content="<!DOCTYPE html><html><body><h1>Xato</h1></body></html>",
        )
        self.assertFalse(r_lang["ok"])
        self.assertEqual(r_lang["rejected_reason"], "language_mismatch")

    def test_diagnoses_misplaced_code_and_react_agent_fixes_it(self):
        diags = diagnose_project_files(self.sandbox.files, sandbox_mode=True)
        self.assertTrue(any(d["source"] == "Struktura" and d["file"] == "app.js" for d in diags))

        # Deterministik ReAct zanjiri: read_file -> write_or_patch_file -> run_terminal(check) -> finish_task
        scripted_steps = [
            '<tool_call>\n{"name": "read_file", "arguments": {"path": "app.js"}}\n</tool_call>',
            '<tool_call>\n{"name": "write_or_patch_file", "arguments": {"path": "app.js", "mode": "write", "content": "const el = document.getElementById(\'title\');\\nif (el) el.textContent = \'Tuzatildi\';"}}\n</tool_call>',
            '<tool_call>\n{"name": "run_terminal", "arguments": {"command": "check"}}\n</tool_call>',
            '<tool_call>\n{"name": "finish_task", "arguments": {"summary": "app.js ichidagi noto\'g\'ri HTML olib tashlandi va to\'g\'ri JS yozildi."}}\n</tool_call>',
        ]
        call_idx = {"i": 0}

        def _fake_llm(msgs, max_tok, temp):
            self.assertEqual(msgs[0]["content"], "Yordamchi.")
            self.assertTrue(
                any(
                    "FOYDALANUVCHI MAQSADI" in str(m.get("content") or "")
                    for m in msgs
                    if m.get("role") == "user"
                )
            )
            i = call_idx["i"]
            call_idx["i"] += 1
            return scripted_steps[min(i, len(scripted_steps) - 1)], "stop"

        persisted_snapshots = []
        gen = run_react_agent_loop(
            llm_generate_fn=_fake_llm,
            base_messages=[
                {"role": "system", "content": "Yordamchi."},
                {"role": "user", "content": "app.js ga HTML tushib qolgan, tuzat."},
            ],
            toolset=self.toolset,
            user_intent_anchor="app.js ga HTML tushib qolgan, tuzat.",
            max_steps=5,
            on_persist_workspace=lambda files: persisted_snapshots.append(dict(files)) or {"id": 1, "files": files},
        )
        events = []
        try:
            while True:
                events.append(next(gen))
        except StopIteration as stop:
            result = stop.value

        self.assertTrue(result["mutated"])
        self.assertEqual(len(persisted_snapshots), 1)
        self.assertIn("getElementById", self.sandbox.files["app.js"])
        self.assertEqual(diagnose_project_files(self.sandbox.files, sandbox_mode=True), [])
        self.assertTrue(
            any(
                e["type"] == "token"
                and (
                    "Tuzatildi" in e.get("text", "")
                    or "to'g'ri JS" in e.get("text", "")
                    or ("app.js" in e.get("text", "") and "yangilandi" in e.get("text", ""))
                )
                for e in events
            )
        )

    def test_loop_breaker_stops_repeated_tool_call(self):
        # Model bir xil read_file chaqiruvini ketma-ket 3 marta yuborsa, loop-breaker uni to'xtatishi kerak
        calls = {"n": 0}

        def _looping_llm(msgs, max_tok, temp):
            calls["n"] += 1
            if calls["n"] <= 3:
                return '<tool_call>{"name": "read_file", "arguments": {"path": "style.css"}}</tool_call>', "stop"
            return "Tekshiruv yakunlandi.", "stop"

        events = list(
            run_react_agent_loop(
                llm_generate_fn=_looping_llm,
                base_messages=[{"role": "system", "content": "Sys"}, {"role": "user", "content": "Tekshir"}],
                toolset=self.toolset,
                user_intent_anchor="Tekshir",
                max_steps=5,
            )
        )
        self.assertTrue(any("LOOP HIMOYASI" in str(e.get("output", "")) for e in events))

    def test_rate_limiter_enforces_burst_and_retry_after(self):
        guard = RateLimitGuard(
            session_window_sec=10.0,
            session_max_requests=2,
            global_window_sec=10.0,
            global_max_requests=10,
            min_gap_sec=0.5,
        )
        ok1, _ = guard.check("s1", now_ts=100.0)
        self.assertTrue(ok1)
        # Too fast (< min_gap_sec)
        ok_fast, retry_fast = guard.check("s1", now_ts=100.1)
        self.assertFalse(ok_fast)
        self.assertGreater(retry_fast, 0.0)
        # Second allowed after gap
        ok2, _ = guard.check("s1", now_ts=101.0)
        self.assertTrue(ok2)
        # Third hits session_max_requests=2 -> 429
        ok3, retry_3 = guard.check("s1", now_ts=102.0)
        self.assertFalse(ok3)
        self.assertGreater(retry_3, 0.0)

    def test_parse_tool_calls_and_intent_anchor(self):
        parsed = parse_tool_calls('<tool_call>\n{"name": "list_files", "arguments": {}}\n</tool_call>')
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["name"], "list_files")

        prompt = build_agent_system_prompt("Asosiy.", "Faqat style.css rangini ko'k qil.")
        self.assertIn("Faqat style.css rangini ko'k qil.", prompt)
        self.assertIn("write_or_patch_file", prompt)
        self.assertIn("search_chat_history", prompt)
        self.assertIn("rollback_snapshot", prompt)


class TestStage3Integrations(unittest.TestCase):
    def setUp(self):
        self.ws_key = "unit_test_stage3_features"
        self.sandbox = WorkspaceSandbox(
            self.ws_key,
            initial_files={
                "index.html": '<!DOCTYPE html><html><body><div id="out"></div><script src="app.js"></script></body></html>',
                "style.css": "body { background: #111; color: #fff; }",
                "app.js": 'const msg = "Ishchi versiya";\nconsole.log(msg);\n',
            },
        )
        self.test_session_a = "unit_stage3_mem_a"
        self.test_session_b = "unit_stage3_mem_b"
        self.created_proj_id = None

    def tearDown(self):
        from sql_engine import clear_chat_history, delete_project

        clear_chat_history(self.test_session_a)
        clear_chat_history(self.test_session_b)
        if self.created_proj_id is not None:
            delete_project(self.created_proj_id)
        if os.path.isdir(self.sandbox.root_dir) and self.sandbox.root_dir.startswith(WORKSPACES_ROOT + os.sep):
            shutil.rmtree(self.sandbox.root_dir, ignore_errors=True)

    def test_memory_search_relevance_gate_and_session_isolation(self):
        from sql_engine import (
            clear_chat_history,
            evaluate_relevance_gate,
            save_chat_message,
            search_session_chat_history,
        )

        # Relevance Gate tekshiruvi
        self.assertTrue(evaluate_relevance_gate(0.62, threshold=0.28)["passed"])
        self.assertFalse(evaluate_relevance_gate(0.14, threshold=0.28)["passed"])

        clear_chat_history(self.test_session_a)
        clear_chat_history(self.test_session_b)

        # Eski mazmunli qaror + shovqin + boshqa sessiyadagi maxfiy xabar
        save_chat_message(self.test_session_a, "user", "Loyiha bazasi uchun PostgreSQL o'rniga SQLite WAL rejimini tanlaymiz.")
        save_chat_message(self.test_session_a, "assistant", "Kelishdik, SQLite WAL rejimi tezkor va lokal ishlaydi.")
        for i in range(6):
            save_chat_message(self.test_session_a, "user", f"Oddiy suhbat xabari #{i} ob-havo yaxshi.")
            save_chat_message(self.test_session_a, "assistant", f"Ha, tushunarli #{i}.")
        save_chat_message(self.test_session_b, "user", "Boshqa sessiya: SQLite WAL maxfiy kaliti 99999.")

        res = search_session_chat_history(
            self.test_session_a,
            "Esingdami, avval SQLite WAL bo'yicha nima qaror qilgandik?",
            top_k=5,
            exclude_recent=4,
            threshold=0.28,
        )
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(len(res["matches"]), 1)
        self.assertTrue(any("SQLite WAL" in m["content"] for m in res["matches"]))
        # Boshqa sessiya ma'lumoti sizib chiqmasligi shart
        self.assertFalse(any("99999" in m["content"] for m in res["matches"]))

        # Aloqasiz savolda Relevance Gate shovqinni rad etishi shart
        irrel = search_session_chat_history(
            self.test_session_a,
            "Kvant kompyuterlarining kubit arxitekturasi",
            top_k=5,
            exclude_recent=4,
            threshold=0.28,
        )
        self.assertEqual(irrel["matches"], [])

        # AgentToolset.search_chat_history orqali integratsiya
        toolset = AgentToolset(
            self.sandbox,
            search_memory_fn=lambda q, lim: search_session_chat_history(self.test_session_a, q, top_k=lim, exclude_recent=4),
        )
        t_res = toolset.execute("search_chat_history", {"query": "SQLite WAL qaror", "limit": 3})
        self.assertTrue(t_res["ok"])
        self.assertIn("SQLite WAL", t_res["output"])

    def test_js_guard_blocks_infinite_loops_eval_and_runtime_errors(self):
        from code_verifier import inspect_js_code_patterns

        # 1. Cheksiz sikl, document.write, eval, tight setInterval aniqlanadi
        bad_code = (
            "while (true) { let a = 1; }\n"
            "document.write('broken');\n"
            "eval('2+2');\n"
            "setInterval(() => {}, 1);\n"
        )
        g = inspect_js_code_patterns(bad_code)
        self.assertFalse(g["ok"])
        codes = {h["code"] for h in g["hazards"]}
        self.assertIn("infinite_while_loop", codes)
        self.assertIn("document_write", codes)
        self.assertIn("unsafe_dynamic_eval", codes)
        self.assertIn("tight_set_interval", codes)

        # 2. String ichidagi 'while (true)' soxta xavf bermasligi kerak
        safe_str = 'const note = "while (true) {} eval()";\nlet i = 0;\nwhile (true) { i++; if (i > 3) break; }\n'
        g_safe = inspect_js_code_patterns(safe_str)
        self.assertTrue(g_safe["ok"], f"Unexpected hazards: {g_safe['hazards']}")

        # 3. diagnose_project_files JSGuard xatosini beradi
        diags = diagnose_project_files({"app.js": "for (;;) { const x = 1; }"}, sandbox_mode=True)
        self.assertTrue(any(d["source"] == "JSGuard" and d["severity"] == "error" for d in diags))

        # 4. AgentToolset xavfli sikl va runtime ReferenceError yozilishini to'sadi
        toolset = AgentToolset(self.sandbox)
        r_loop = toolset.write_or_patch_file("app.js", mode="write", content="while (true) { Math.random(); }")
        self.assertFalse(r_loop["ok"])
        self.assertEqual(r_loop["rejected_reason"], "unsafe_js_pattern")

        r_runtime = toolset.write_or_patch_file("app.js", mode="write", content="console.log(notDefinedVariable123);")
        self.assertFalse(r_runtime["ok"])
        self.assertEqual(r_runtime["rejected_reason"], "js_runtime_error")
        self.assertIn("ReferenceError", r_runtime["error"])

        # Original app.js buzilmagan bo'lishi kerak
        self.assertIn("Ishchi versiya", self.sandbox.files["app.js"])

    def test_auto_pre_edit_snapshot_and_one_click_rollback(self):
        from sql_engine import (
            create_manual_snapshot,
            get_project_snapshots,
            restore_project_snapshot,
            save_project,
        )

        saved = save_project(
            title="Stage3 Snapshot Test",
            category="web_app",
            files=dict(self.sandbox.files),
            session_id=self.test_session_a,
        )
        self.created_proj_id = saved["id"]

        toolset = AgentToolset(
            self.sandbox,
            on_before_first_mutation=lambda pre_files: create_manual_snapshot(
                self.created_proj_id, pre_files, label="Agent tahriridan oldin"
            ),
            rollback_snapshot_fn=lambda sid=None: restore_project_snapshot(self.created_proj_id, snapshot_id=sid),
        )

        # Agent faylni tahrirlaydi -> avtomatik pre-edit snapshot yaratiladi
        r_write = toolset.write_or_patch_file("app.js", mode="write", content='const msg = "Yangi versiya";\nconsole.log(msg);\n')
        self.assertTrue(r_write["ok"])
        self.assertTrue(toolset.pre_edit_snapshot_created)
        snaps = get_project_snapshots(self.created_proj_id)
        self.assertEqual(len(snaps), 1)
        self.assertIn("Agent tahriridan oldin", snaps[0]["label"])
        self.assertIn("Yangi versiya", self.sandbox.files["app.js"])

        # 1 ta amal bilan rollback_snapshot -> eski ishchi holatga qaytadi
        r_rb = toolset.execute("rollback_snapshot", {})
        self.assertTrue(r_rb["ok"])
        self.assertIn("Ishchi versiya", self.sandbox.files["app.js"])
        self.assertGreaterEqual(r_rb["restored_project"]["snapshots_count"], 1)

    def test_system_monitor_detects_active_gguf_and_telemetry(self):
        from system_monitor import get_realtime_diagnostics

        diag = get_realtime_diagnostics(BACKEND_DIR, fast=True)
        self.assertIn("ram", diag)
        self.assertIn("cpu", diag)
        self.assertIn("disk", diag)
        self.assertGreater(diag["ram"]["total_gb"], 0)
        # Agar GGUF fayli mavjud bo'lsa, model_size_mb > 1000 bo'lishi kerak (eski 1930 fallback emas)
        gguf_path = next(
            (
                os.path.join(BACKEND_DIR, name)
                for name in ("model_qwen35_4b_q5_k_m.gguf", "model_qwen3_8b_q4_k_m.gguf", "model.gguf")
                if os.path.exists(os.path.join(BACKEND_DIR, name))
            ),
            None,
        )
        if gguf_path:
            expected_mb = round(os.path.getsize(gguf_path) / (1024 * 1024), 1)
            self.assertAlmostEqual(diag["disk"]["model_size_mb"], expected_mb, delta=0.5)


class TestAccuracyAndRuntimeStability(unittest.TestCase):
    def test_uzbek_backticked_function_and_inline_examples_extraction(self):
        from code_verifier import (
            _detect_target_function_name,
            extract_prompt_example_tests,
            verify_assistant_response,
        )

        prompt = (
            "JavaScript'da `twoSum(nums, target)` funksiyasini yoz. "
            "Misol: twoSum([2,7,11,15], 9) -> [0,1], twoSum([3,2,4], 6) -> [1,2]"
        )
        fn_name = _detect_target_function_name(prompt)
        self.assertEqual(fn_name, "twoSum")

        examples = extract_prompt_example_tests(prompt)
        self.assertEqual(examples["function_name"], "twoSum")
        cases = examples["cases"]
        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0]["expected"], [0, 1])
        self.assertEqual(cases[1]["expected"], [1, 2])

        # Ko'p blokli javob (1-blok funksiya, 2-blok console.log misoli) false ReferenceError bermasligi shart
        multi_block_reply = (
            "Mana yechim:\n\n"
            "```javascript\n"
            "export function twoSum(nums, target) {\n"
            "  const seen = new Map();\n"
            "  for (let i = 0; i < nums.length; i++) {\n"
            "    const diff = target - nums[i];\n"
            "    if (seen.has(diff)) return [seen.get(diff), i];\n"
            "    seen.set(nums[i], i);\n"
            "  }\n"
            "  return [];\n"
            "}\n"
            "```\n\n"
            "Sinash:\n\n"
            "```js\n"
            "console.log(twoSum([2, 7, 11, 15], 9));\n"
            "```\n"
        )
        report = verify_assistant_response(user_prompt=prompt, assistant_reply=multi_block_reply)
        self.assertIsNotNone(report)
        self.assertTrue(report["passed"], f"Expected multi-block ESM JS to pass, got: {report}")
        self.assertGreaterEqual(report.get("passed_cases", 0), 2)

    def test_react_router_does_not_hijack_standalone_problems(self):
        from react_agent import should_use_react_agent

        # Workspace ochiq bo'lsa ham mustaqil JS / matematika masalasi ReAct web-loyiha agentiga tushmasligi shart
        self.assertFalse(
            should_use_react_agent(
                is_project_code_task=False,
                has_live_workspace=True,
                has_terminal_context=False,
                user_query="JavaScript'da twoSum(nums, target) funksiyasini yoz va xato chiqmasligini tekshir",
                is_continue_last=False,
                is_standalone_code_problem=True,
            )
        )
        self.assertFalse(
            should_use_react_agent(
                is_project_code_task=False,
                has_live_workspace=True,
                has_terminal_context=False,
                user_query="Daftar va ruchka birga 11000 so'm. Xatosini tuzat va yech.",
                is_continue_last=False,
                is_standalone_code_problem=False,
            )
        )
        # Haqiqiy web-loyiha tahriri esa ReAct agentga tushishi kerak
        self.assertTrue(
            should_use_react_agent(
                is_project_code_task=True,
                has_live_workspace=True,
                has_terminal_context=False,
                user_query="style.css rangini o'zgartir va index.html ni tuzat",
                is_continue_last=False,
                is_standalone_code_problem=False,
            )
        )

    def test_runtime_cancellation_is_session_and_req_id_isolated(self):
        from app import LlamaCppRuntime, _is_math_or_logic_query, _is_staged_sequence_request
        from react_agent import should_use_react_agent
        from uzbek_nlp import analyze_uzbek_query

        rt = LlamaCppRuntime()
        s1_req, s1_epoch = rt.start_session_request("sess_A", client_request_id="req-A1")
        s2_req, s2_epoch = rt.start_session_request("sess_B", client_request_id="req-B1")

        # Boshqa sessiya boshlanganda sess_A bekor bo'lmasligi shart
        self.assertFalse(rt.is_cancelled("sess_A", s1_req, s1_epoch))
        self.assertFalse(rt.is_cancelled("sess_B", s2_req, s2_epoch))

        # Eski/noma'lum client_request_id kelishi hech bir faol so'rovni o'ldirmasligi shart
        rt.cancel_current(client_request_id="stale-req-000")
        self.assertFalse(rt.is_cancelled("sess_A", s1_req, s1_epoch))
        self.assertFalse(rt.is_cancelled("sess_B", s2_req, s2_epoch))

        # Faqat req-A1 bekor qilinganda sess_A to'xtaydi, sess_B esa davom etadi
        rt.cancel_current(client_request_id="req-A1")
        self.assertTrue(rt.is_cancelled("sess_A", s1_req, s1_epoch))
        self.assertFalse(rt.is_cancelled("sess_B", s2_req, s2_epoch))

        # Matematika / mantiq aniqlovchisi No-Think sampling uchun aniq ishlashi kerak
        self.assertTrue(
            _is_math_or_logic_query(
                "Daftar va ruchka birga 11000 so'm. Daftar ruchkadan 10000 so'm qimmat. Ruchka qancha turadi?",
                {"intent": "general_chat"},
            )
        )
        self.assertFalse(_is_math_or_logic_query("Salom, qalaysan?", {"intent": "greeting"}))

        # Typo bilan yozilgan JS imkoniyat savoli matematik masala sifatida belgilanmasligi kerak
        typo_nlp = analyze_uzbek_query("menga javascripot bo'yihca masalalrni yechib bera olasanmi")
        self.assertTrue(typo_nlp.get("has_coding"))
        self.assertFalse(
            _is_math_or_logic_query(
                "menga javascripot bo'yihca masalalrni yechib bera olasanmi",
                typo_nlp,
            )
        )

        # Ketma-ket bosqichli so'rovlar aniqlanishi va ReAct agentga tushib qolmasligi kerak
        staged_q = "landing page uchun avval javascript kodini yoz keyin html keyin css"
        self.assertTrue(_is_staged_sequence_request(staged_q.lower()))
        self.assertFalse(
            should_use_react_agent(
                is_project_code_task=False,
                has_live_workspace=False,
                has_terminal_context=False,
                user_query=staged_q,
                is_continue_last=False,
                is_staged_sequence_req=True,
            )
        )


class TestSystemicHardening(unittest.TestCase):
    def test_commented_imports_and_dom_ids_do_not_trigger_false_diagnostics(self):
        from workspace_context import validate_html_js_dom_sync
        from code_verifier import inspect_project_dependencies

        files = {
            "index.html": '<!DOCTYPE html><html><body><div id="app"></div><!-- <div id="commentedOutHtml"></div> --></body></html>',
            "app.js": (
                '// import fakePkg from "nonexistent-comment-pkg";\n'
                '/* const x = require("another-comment-pkg");\n'
                '   document.getElementById("ghostIdInComment"); */\n'
                'const el = document.getElementById("app");\n'
                'if (el) el.textContent = "OK";\n'
            ),
        }
        dom_sync = validate_html_js_dom_sync(files)
        self.assertTrue(dom_sync["ok"], f"False DOM mismatch: {dom_sync['missing_ids']}")
        deps = inspect_project_dependencies(files, sandbox_mode=True)
        self.assertEqual(deps["missing"], [], f"False missing pkg: {deps['missing']}")
        self.assertEqual(diagnose_project_files(files, sandbox_mode=True), [])

    def test_rate_limit_refund_and_sandbox_runtime_info(self):
        guard = RateLimitGuard(session_window_sec=10.0, session_max_requests=1, global_window_sec=10.0, global_max_requests=5, min_gap_sec=0.0)
        ok1, _ = guard.check("s_ref", now_ts=10.0)
        self.assertTrue(ok1)
        ok_block, _ = guard.check("s_ref", now_ts=10.1)
        self.assertFalse(ok_block)
        guard.refund("s_ref")
        ok_after, _ = guard.check("s_ref", now_ts=10.2)
        self.assertTrue(ok_after)

        sb = WorkspaceSandbox("unit_test_runtime_info", initial_files={"app.js": "console.log(1);"})
        try:
            r_node_v = sb.run_command("node -v")
            self.assertTrue(r_node_v["ok"])
            self.assertIn("Node.js", r_node_v["output"])

            r_py_v = sb.run_command("python -V")
            self.assertTrue(r_py_v["ok"])
            self.assertIn("Python", r_py_v["output"])

            r_pip = sb.run_command("pip list")
            self.assertTrue(r_pip["ok"])
        finally:
            if os.path.isdir(sb.root_dir) and sb.root_dir.startswith(WORKSPACES_ROOT + os.sep):
                shutil.rmtree(sb.root_dir, ignore_errors=True)

    def test_fenced_patch_preserves_existing_file_and_applies_surgically(self):
        sb = WorkspaceSandbox(
            "unit_test_fenced_patch",
            initial_files={
                "index.html": '<!DOCTYPE html><html><body><h1 id="h">Eski</h1><script src="app.js"></script></body></html>',
                "app.js": 'const header = document.getElementById("h");\nif (header) header.textContent = "Eski";\n// Saqlanadigan izoh\n',
            },
        )
        try:
            toolset = AgentToolset(sb)
            patch_reply = (
                "Mana tuzatish:\n"
                "```patch:app.js\n"
                "<<<<<<< SEARCH\n"
                'if (header) header.textContent = "Eski";\n'
                "=======\n"
                'if (header) header.textContent = "Yangi";\n'
                ">>>>>>> REPLACE\n"
                "```"
            )
            calls = {"n": 0}

            def _patch_llm(msgs, max_tok, temp):
                calls["n"] += 1
                return patch_reply, "stop"

            events = list(
                run_react_agent_loop(
                    llm_generate_fn=_patch_llm,
                    base_messages=[{"role": "system", "content": "Sys"}, {"role": "user", "content": "app.js matnini Yangi ga o'zgartir"}],
                    toolset=toolset,
                    user_intent_anchor="app.js matnini Yangi ga o'zgartir",
                    max_steps=3,
                )
            )
            self.assertIn('"Yangi"', sb.files["app.js"])
            self.assertIn("// Saqlanadigan izoh", sb.files["app.js"])
            self.assertTrue(any(e["type"] == "agent_step" and e.get("tool") == "write_or_patch_file" and e.get("ok") for e in events))
        finally:
            if os.path.isdir(sb.root_dir) and sb.root_dir.startswith(WORKSPACES_ROOT + os.sep):
                shutil.rmtree(sb.root_dir, ignore_errors=True)


class TestUzbekPrecisionAndP0P1Upgrades(unittest.TestCase):
    def test_uzbek_nlp_preserves_tech_loanwords_and_expands_concepts(self):
        from uzbek_nlp import (
            analyze_uzbek_query,
            expand_uzbek_search_terms,
            normalize_colloquial_uzbek_spelling,
            stem_uzbek_word,
        )

        # Texnik so'zlar g->k bilan buzilmasligi shart
        for tech_word in ("debug", "config", "dialog", "flag", "blog", "catalog"):
            self.assertEqual(stem_uzbek_word(tech_word)["stem"], tech_word)

        # Haqiqiy o'zbekcha tovush almashishi to'g'ri tiklanishi kerak
        self.assertEqual(stem_uzbek_word("yuragi")["stem"], "yurak")
        self.assertEqual(stem_uzbek_word("qishlog'ida")["stem"], "qishloq")

        # Kirill va og'zaki o'zbekcha normalizatsiyasi
        cyr_nlp = analyze_uzbek_query("Асинхрон дастурлаш нима ва қачон ишлатилади?")
        self.assertTrue(cyr_nlp["is_cyrillic"])
        self.assertIn("asinxron", cyr_nlp["normalized_query"].lower())
        self.assertIn("asyncio", cyr_nlp["expanded_concepts"])

        colloq = normalize_colloquial_uzbek_spelling("nma qandey tushintir ozbekcha")
        self.assertIn("nima", colloq.lower())
        self.assertIn("qanday", colloq.lower())
        self.assertIn("tushuntir", colloq.lower())
        self.assertIn("o'zbekcha", colloq.lower())

        concepts = expand_uzbek_search_terms("Monolit va mikroservis farqi")
        self.assertIn("monolit", concepts)
        self.assertIn("mikroservis", concepts)

    def test_fact_first_precision_rag_hits_exact_and_blocks_noise(self):
        from rag_engine import HybridUzbekRAGEngine

        rag = HybridUzbekRAGEngine()
        self.assertGreaterEqual(len(rag.chunks), 24)

        # Aniq o'zbekcha / kirillcha / texnik faktlarni yuqori aniqlikda topishi kerak
        r_arch = rag.retrieve("Kichik jamoa uchun monolit yaxshimi yoki mikroservis?", top_k=2, relevance_threshold=0.22)
        self.assertTrue(r_arch["accepted_chunks"], "Expected exact hit for Monolit vs Mikroservis")
        self.assertIn("Monolit", r_arch["accepted_chunks"][0]["title"])

        r_cyr = rag.retrieve("Амир Темур қачон туғилган?", top_k=2, relevance_threshold=0.22)
        self.assertTrue(r_cyr["accepted_chunks"], "Expected exact hit for Cyrillic Amir Temur query")
        self.assertIn("Amir Temur", r_cyr["accepted_chunks"][0]["title"])

        r_sec = rag.retrieve("SQL injection hujumidan qanday himoyalanish kerak?", top_k=2, relevance_threshold=0.22)
        self.assertTrue(r_sec["accepted_chunks"])
        self.assertIn("SQL Injection", r_sec["accepted_chunks"][0]["title"])

        # Shovqin va aloqasiz savollarda QAT'IY 0 ta natija qaytarishi shart (Zero-Noise Gate)
        for noisy_q in (
            "Bugun ob-havo qanday bo'ladi?",
            "Kvant teleportatsiyasi nazariyasi qanday ishlaydi?",
            "Salom, ishlaring yaxshimi?",
        ):
            r_noise = rag.retrieve(noisy_q, top_k=2, relevance_threshold=0.24)
            self.assertEqual(r_noise["accepted_chunks"], [], f"Noise leaked for query: {noisy_q}")

        # Ochiq loyiha fayllaridan aniq fakt qidiruvi
        ws_hits = rag.search_workspace_facts(
            "calculateTotal funksiyasi qayerda",
            workspace_files={"utils.js": "export function calculateTotal(items) {\n  return items.length;\n}\n"},
        )
        self.assertEqual(len(ws_hits), 1)
        self.assertIn("utils.js", ws_hits[0]["title"])

    def test_advisor_arch_routing_never_demoted_to_casual(self):
        from app import classify_chat_profile, compute_adaptive_token_budget
        from uzbek_nlp import analyze_uzbek_query

        q_adv = "Kichik jamoa uchun monolit yaxshimi yoki mikroservis, maslahat ber?"
        nlp_adv = analyze_uzbek_query(q_adv)
        profile = classify_chat_profile(q_adv, nlp_adv)
        self.assertEqual(profile, "advisor_arch")
        ans_budget, _ = compute_adaptive_token_budget(
            q_adv, nlp_adv, profile, available_ctx_tokens=6000, effective_thinking=False
        )
        self.assertGreaterEqual(ans_budget, 1200)

        # Oddiy salomlashish esa baribir casual qolishi kerak
        q_hi = "Salom"
        self.assertEqual(classify_chat_profile(q_hi, analyze_uzbek_query(q_hi)), "casual")

    def test_search_in_files_outline_and_non_vanilla_workspace_context(self):
        from workspace_context import build_selective_workspace_context

        py_files = {
            "server.py": (
                "class AuthService:\n"
                "    def verify_token(self, token: str) -> bool:\n"
                "        return token.startswith('ok_')\n\n"
                "async def handle_login(user):\n"
                "    return True\n"
            ),
            "helpers.ts": (
                "export interface UserDto { id: number; }\n"
                "export const formatUser = (u: UserDto) => `#${u.id}`;\n"
            ),
        }
        ctx = build_selective_workspace_context(
            {"title": "Python API", "files": py_files},
            "auth token tekshir",
            live_files=py_files,
            active_file="server.py",
        )
        self.assertNotIn("hozircha bo'sh", ctx)
        self.assertIn("server.py:verify_token", ctx)
        self.assertIn("helpers.ts:formatUser", ctx)

        sb = WorkspaceSandbox("unit_test_grep_outline", initial_files=py_files)
        try:
            toolset = AgentToolset(sb)
            g_res = toolset.execute("search_in_files", {"query": "verify_token"})
            self.assertTrue(g_res["ok"])
            self.assertIn("server.py:2", g_res["output"])

            o_py = toolset.execute("get_file_outline", {"path": "server.py"})
            self.assertTrue(o_py["ok"])
            self.assertIn("AuthService", o_py["output"])
            self.assertIn("handle_login", o_py["output"])

            o_ts = toolset.execute("get_file_outline", {"path": "helpers.ts"})
            self.assertTrue(o_ts["ok"])
            self.assertIn("UserDto", o_ts["output"])
            self.assertIn("formatUser", o_ts["output"])
        finally:
            if os.path.isdir(sb.root_dir) and sb.root_dir.startswith(WORKSPACES_ROOT + os.sep):
                shutil.rmtree(sb.root_dir, ignore_errors=True)

    def test_react_static_kv_prefix_and_final_check_self_heal(self):
        # 1. KV-cache prefiksi: ikki xil foydalanuvchi savolida msgs[0]["content"] baytma-bayt bir xil bo'lishi shart!
        sb = WorkspaceSandbox(
            "unit_test_kv_self_heal",
            initial_files={
                "index.html": '<!DOCTYPE html><html><body><div id="app"></div><script src="app.js"></script></body></html>',
                "app.js": 'const x = document.getElementById("app");\n',
            },
        )
        try:
            captured_sys: list[str] = []

            def _capture_llm(msgs, max_tok, temp):
                captured_sys.append(msgs[0]["content"])
                return "Yakunlandi.", "stop"

            for q_text in ("Birinchi savol: rangni o'zgartir", "Ikkinchi savol: tugma qo'sh"):
                list(
                    run_react_agent_loop(
                        llm_generate_fn=_capture_llm,
                        base_messages=[{"role": "system", "content": "Statik tizim."}, {"role": "user", "content": q_text}],
                        toolset=AgentToolset(sb),
                        user_intent_anchor=q_text,
                        max_steps=2,
                    )
                )
            self.assertGreaterEqual(len(captured_sys), 2)
            self.assertTrue(all(s == captured_sys[0] for s in captured_sys))

            # 2. Self-Heal: agent DOM ID xatosi bor HTML/JS yozib finish_task qilsa, yakuniy check xatoni topib avto-tuzatadi
            ts_heal = AgentToolset(sb)
            step_calls = {"i": 0}
            scripted = [
                # 1-qadam: JS da index.html da yo'q #ghostBtn ni ishlatib, tekshirmasdan finish_task ga o'tadi
                '<tool_call>{"name": "write_or_patch_file", "arguments": {"path": "app.js", "mode": "write", "content": "const b = document.getElementById(\'ghostBtn\');\\nif (b) b.textContent = \'OK\';"}}</tool_call>',
                '<tool_call>{"name": "finish_task", "arguments": {"summary": "Yozildi"}}</tool_call>',
                # 3-qadam (Self-Heal avtomatik chaqiradi): index.html ga ghostBtn ni qo'shib xatoni yopadi
                '<tool_call>{"name": "write_or_patch_file", "arguments": {"path": "index.html", "mode": "write", "content": "<!DOCTYPE html><html><body><div id=\\"app\\"></div><button id=\\"ghostBtn\\">OK</button><script src=\\"app.js\\"></script></body></html>"}}</tool_call>',
            ]

            def _heal_llm(msgs, max_tok, temp):
                idx = step_calls["i"]
                step_calls["i"] += 1
                return scripted[min(idx, len(scripted) - 1)], "stop"

            events = list(
                run_react_agent_loop(
                    llm_generate_fn=_heal_llm,
                    base_messages=[{"role": "system", "content": "Sys"}, {"role": "user", "content": "ghostBtn qo'sh"}],
                    toolset=ts_heal,
                    user_intent_anchor="ghostBtn qo'sh",
                    max_steps=4,
                )
            )
            self.assertTrue(
                any(
                    str(e.get("args_preview") or "").startswith("check (self-heal") and e.get("ok")
                    for e in events
                )
            )
            self.assertIn('id="ghostBtn"', sb.files["index.html"])
        finally:
            if os.path.isdir(sb.root_dir) and sb.root_dir.startswith(WORKSPACES_ROOT + os.sep):
                shutil.rmtree(sb.root_dir, ignore_errors=True)

    def test_deep_uzbek_comprehension_constraints_and_typo_tolerance(self):
        from rag_engine import HybridUzbekRAGEngine
        from react_agent import should_use_react_agent
        from uzbek_nlp import (
            build_uzbek_intent_hint,
            expand_uzbek_search_terms,
            extract_uzbek_constraints,
            normalize_colloquial_uzbek_spelling,
        )

        # 1. Chat-o'zbekcha / SMS qisqartma va imlo xatolari normalizatsiyasi (kod bloklari daxlsiz)
        chat_norm = normalize_colloquial_uzbek_spelling(
            "lkn sifat ozgarmasligi aksinxha yaxwi rivojlanishi kk, buning ucn bn yordam qber, tushunmadm"
        )
        for expected in ("lekin", "aksincha", "yaxshi", "kerak", "uchun", "bilan", "qilib ber", "tushunmadim"):
            self.assertIn(expected, chat_norm.lower())

        code_msg = "Kod:\n```js\nconst bn = kk;\n```"
        self.assertEqual(normalize_colloquial_uzbek_spelling(code_msg), code_msg)

        # 2. Fonetik va 1-harfli xato bilan texnik tushuncha topish (monalit / mikroserivs)
        typo_concepts = expand_uzbek_search_terms("monalit va mikroserivs farqi")
        self.assertIn("monolit", typo_concepts)
        self.assertIn("mikroservis", typo_concepts)

        rag = HybridUzbekRAGEngine()
        self.assertGreaterEqual(len(rag.chunks), 28)
        r_typo = rag.retrieve("monalit va mikroserivs farqi", top_k=2, relevance_threshold=0.20)
        self.assertTrue(r_typo["accepted_chunks"])
        self.assertIn("Monolit", r_typo["accepted_chunks"][0]["title"])

        from sql_engine import search_fts5_knowledge
        fts_typo = search_fts5_knowledge("monalit bn mikroserivs farqi nma, 2 jumlada tuwuntir", top_k=2)
        self.assertFalse(any("Hoisting" in (h.get("title") or "") for h in fts_typo))

        r_ttft = rag.retrieve("TTFT va tokens/s tezligi farqi nima?", top_k=2, relevance_threshold=0.20)
        self.assertTrue(r_ttft["accepted_chunks"])
        self.assertIn("TTFT", r_ttft["accepted_chunks"][0]["title"])

        # 3. Mantiqiy cheklovlar: zidiyat/saqlash, ko'p qismli so'rov, format va faqat-savol himoyasi
        c_contrast = extract_uzbek_constraints("Ha lekin sifat o'zgarmasligi aksinxha rivojlanishi kerak hamda tushunishni ham yana o'rgan")
        self.assertTrue(c_contrast["has_contrast_preservation"])
        self.assertTrue(c_contrast["is_multipart"])

        c_ro = extract_uzbek_constraints("Bu hali savol, hech narsa qilma, faqat 2 jumlada tushuntir")
        self.assertTrue(c_ro["is_question_only"])
        self.assertIn("2 jumla", c_ro["format_constraint"])

        # Read-only savolda ReAct agent faqat o'qish rejimida (allow_file_mutations=False) ishlab fayllarga tegmasligi shart
        import tempfile as _tmp
        with _tmp.TemporaryDirectory(prefix="studio_ephemeral_") as _ro_dir:
            ro_sb = WorkspaceSandbox("ephemeral_ro_check", initial_files={"index.html": "<h1>OK</h1>"}, root_dir_override=_ro_dir)
            ro_tools = AgentToolset(ro_sb, allow_file_mutations=not c_ro["is_question_only"])
            self.assertFalse(ro_tools.allow_file_mutations)
            self.assertFalse(ro_tools.write_or_patch_file("index.html", "write", content="<h1>X</h1>")["ok"])
        self.assertTrue(
            should_use_react_agent(
                is_project_code_task=True,
                has_live_workspace=True,
                has_terminal_context=False,
                user_query="index.html da xato bormi, bu hali savol hech narsa qilma",
                is_continue_last=False,
                is_question_only=c_ro["is_question_only"],
            )
        )

        # Olmosh/davomiy savol yo'nalishi (prior assistant/user konteksti bilan)
        hint = build_uzbek_intent_hint(
            "Uni 2 jumlada tushuntir",
            prior_user_topic="Monolit va mikroservis farqi",
        )
        self.assertIn("Monolit va mikroservis farqi", hint)
        self.assertIn("2 jumla", hint)


if __name__ == "__main__":
    unittest.main()
