"""
Part 1 Regression & Unit Tests (P0 #1-#6 and P1 #7, #9, #11, #12).
All tests isolate temporary workspaces/files or clean up created DB rows.
"""
import os
import shutil
import sys
import tempfile
import unittest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app as backend_app
from agent_tools import AgentToolset
from rag_engine import HybridUzbekRAGEngine
from react_agent import (
    build_agent_system_prompt,
    extract_fenced_files_for_toolset,
    parse_tool_calls,
    should_use_react_agent,
)
from sandbox import WorkspaceSandbox, normalize_sandbox_relpath
from sql_engine import (
    add_knowledge_item,
    add_training_sample,
    delete_knowledge_item,
    delete_project,
    delete_training_sample,
    get_connection,
    get_project_snapshots,
    init_db,
    restore_project_snapshot,
    save_chat_message,
    save_project,
    search_session_chat_history,
    verify_and_repair_project_files,
)
from uzbek_nlp import (
    analyze_uzbek_query,
    extract_uzbek_constraints,
    normalize_colloquial_uzbek_spelling,
)


class TestAuditPart1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def test_p0_1_training_sample_endpoint_kwargs(self):
        req = backend_app.AddTrainingSampleRequest(
            category="uzbek_qa",
            prompt="SQLite WAL nima?",
            response="Write-Ahead Logging rejimi o'qish va yozishni parallellashtiradi.",
            notes="Test eslatma",
        )
        res = backend_app.api_add_training_sample(req)
        self.assertTrue(res["ok"])
        sid = res["id"]
        self.assertEqual(res["sample"]["instruction"], "SQLite WAL nima?")
        try:
            self.assertEqual(res["sample"]["category"], "uzbek_qa")
        finally:
            delete_training_sample(sid)

    def test_p0_2_and_p1_9_kv_cache_and_cancel_refund(self):
        rt = backend_app.LlamaCppRuntime()

        class DummyLLM:
            def __init__(self):
                self.reset_calls = 0

            def reset(self):
                self.reset_calls += 1

        dummy = DummyLLM()
        rt.llm = dummy
        rt.cache_dirty = True

        # Busy inference_lock sets pending_kv_reset instead of unsafely calling reset()
        rt.inference_lock.acquire()
        try:
            cleared_now = rt.clear_kv_cache_safe(force=True)
            self.assertFalse(cleared_now)
            self.assertTrue(rt.pending_kv_reset)
            self.assertEqual(dummy.reset_calls, 0)
        finally:
            rt.inference_lock.release()

        # Once unlocked, clear_kv_cache_safe clears cleanly
        self.assertTrue(rt.clear_kv_cache_safe(force=False))
        self.assertFalse(rt.pending_kv_reset)
        self.assertFalse(rt.cache_dirty)
        self.assertEqual(dummy.reset_calls, 1)

        # Cancel refund gating: unknown client_request_id returns did_cancel=False
        rt.start_session_request("sess_a", "req_1")
        _, did_cancel_wrong = rt.cancel_current("req_nonexistent")
        self.assertFalse(did_cancel_wrong)
        _, did_cancel_real = rt.cancel_current("req_1")
        self.assertTrue(did_cancel_real)

    def test_p0_4_relative_import_and_tsx_verification(self):
        with tempfile.TemporaryDirectory(prefix="studio_ephemeral_") as tmp:
            sb = WorkspaceSandbox(
                "ephemeral_p0_4",
                initial_files={"utils.js": "export const double = (n) => n * 2;\n"},
                root_dir_override=tmp,
            )
            tools = AgentToolset(sb)
            res = tools.write_or_patch_file(
                "main.js",
                "write",
                content="import { double } from './utils.js';\nconsole.log(double(21));\n",
            )
            self.assertTrue(res["ok"], f"Relative import must not be rejected: {res}")

            tsx_res = tools.write_or_patch_file(
                "Card.tsx",
                "write",
                content="export function Card({ title }: { title: string }) { return <div>{title}</div>; }\n",
            )
            self.assertTrue(tsx_res["ok"], f"Valid TSX should pass: {tsx_res}")

    def test_p0_5_extractor_last_block_and_non_web_no_boilerplate(self):
        # Multiple HTML blocks -> takes last (repaired) block
        multi_html = (
            "Old draft:\n```html\n<div>Old</div>\n```\n"
            "Final version:\n```html\n<!DOCTYPE html><html><body><h1>Final</h1></body></html>\n```"
        )
        extracted_web = backend_app._extract_project_files_from_reply(
            multi_html,
            existing_files=None,
            require_html_for_new_project=True,
        )
        self.assertIsNotNone(extracted_web)
        self.assertIn("Final", extracted_web["index.html"])
        self.assertNotIn("Old", extracted_web["index.html"])

        # Pure Python named block -> must NOT inject index.html / style.css / app.js
        py_reply = "```python:calc.py\ndef add(a, b):\n    return a + b\n```"
        extracted_py = backend_app._extract_project_files_from_reply(
            py_reply,
            existing_files=None,
            require_html_for_new_project=False,
        )
        self.assertIsNotNone(extracted_py)
        self.assertEqual(list(extracted_py.keys()), ["calc.py"])

    def test_p0_6_verify_and_repair_checks_extra_js_without_app_js(self):
        repaired, report = verify_and_repair_project_files(
            {
                "index.html": '<!DOCTYPE html><html><body><div id="root"></div><script type="module" src="src/main.js"></script></body></html>',
                "src/main.js": 'const x = document.getElementById("root");\nif (x) x.textContent = "OK";',
            }
        )
        self.assertIn("src/main.js", repaired)
        self.assertIn("src/main.js", report["files_verified"])
        self.assertIn("JS va index.html DOM ID", "\n".join(report["checks"]))

    def test_p1_7_sandbox_ephemeral_tmp_and_subpath_allowance_and_pip_isolation(self):
        self.assertEqual(normalize_sandbox_relpath("src/app.py"), "src/app.py")
        self.assertEqual(normalize_sandbox_relpath("tests/server.ts"), "tests/server.ts")
        self.assertIsNone(normalize_sandbox_relpath("app.py"))
        self.assertIsNone(normalize_sandbox_relpath("src/.env"))

        with tempfile.TemporaryDirectory(prefix="studio_ephemeral_") as tmp:
            sb = WorkspaceSandbox(
                "ephemeral_ws_test",
                initial_files={"src/app.py": "print('isolated ok')\n"},
                root_dir_override=tmp,
            )
            self.assertEqual(sb.root_dir, os.path.realpath(tmp))
            run_py = sb.run_command("run src/app.py")
            self.assertTrue(run_py["ok"], f"src/app.py failed: {run_py}")
            self.assertIn("isolated ok", run_py["output"])

            pip_res = sb.run_command("pip list")
            self.assertTrue(pip_res["ok"])
            self.assertIn("ajratilgan", pip_res["output"])
            self.assertNotIn("fastapi", pip_res["output"].lower())

    def test_p1_9_agent_tools_and_react_parser_hardening(self):
        # Self-closing & multiline <tool> parsing
        calls = parse_tool_calls(
            '<tool name="list_files" />\n<tool\n name="inspect_environment"\n />'
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["name"], "list_files")
        self.assertEqual(calls[1]["name"], "inspect_environment")

        # Prompt flags: read-only & ephemeral search hidden when disabled
        prompt_ro = build_agent_system_prompt(
            "Asosiy tizim.",
            "app.js nima qiladi?",
            allow_file_mutations=False,
            ephemeral_search_enabled=False,
        )
        self.assertIn("[READ-ONLY]:", prompt_ro)
        self.assertNotIn("web_search_ephemeral", prompt_ro)
        self.assertNotIn("rollback_snapshot", prompt_ro)

        # should_use_react_agent keeps tools active on question-only if workspace exists
        self.assertTrue(
            should_use_react_agent(
                is_project_code_task=False,
                has_live_workspace=True,
                has_terminal_context=False,
                user_query="Bu hali savol, faylga tegma, app.js nima qiladi?",
                is_continue_last=False,
                is_question_only=True,
            )
        )

        # Truncated fence salvage
        salvaged = extract_fenced_files_for_toolset(
            "```tsx:src/App.tsx\nexport const X = 1;\n",
            {},
        )
        self.assertEqual(salvaged, [("src/App.tsx", "write", "export const X = 1;")])

        # Invalid delete/rename must NOT burn pre-edit snapshot; multi_edit handles SEARCH literals; rollback clears diagnostics
        snaps_created = []
        with tempfile.TemporaryDirectory(prefix="studio_ephemeral_") as tmp:
            sb = WorkspaceSandbox(
                "ephemeral_tools_guard",
                initial_files={"a.js": "const a = 1;\n"},
                root_dir_override=tmp,
            )

            def _snap(files):
                snaps_created.append(dict(files))
                return {"id": 999, "label": "pre"}

            tools = AgentToolset(
                sb,
                on_before_first_mutation=_snap,
                rollback_snapshot_fn=lambda sid=None: {"id": 999, "files": {"a.js": "const a = 1;\n"}},
            )
            self.assertFalse(tools.delete_file("missing.js")["ok"])
            self.assertFalse(tools.rename_file("missing.js", "b.js")["ok"])
            self.assertEqual(len(snaps_created), 0)

            me = tools.multi_edit("a.js", [{"search": "const a = 1;", "replace": "const a = '<<<<<<< SEARCH';"}])
            self.assertTrue(me["ok"], f"multi_edit failed: {me}")
            self.assertEqual(len(snaps_created), 1)
            self.assertIn("<<<<<<< SEARCH", sb.files["a.js"])

            tools.last_diagnostics = [{"file": "a.js", "line": 1, "message": "err"}]
            tools.rollback_snapshot()
            self.assertEqual(tools.last_diagnostics, [])

    def test_p1_11_uzbek_nlp_and_rag_fixes(self):
        # Word-boundary smalltalk check: nazorat/yaxshilash/xayriya must NOT be swallowed as casual smalltalk
        for q in (
            "Sifatni nazorat qilish haqida ma'lumot ber",
            "Kodni yaxshilash qoidalari nima?",
            "Xayriya fondi tuzish arxitekturasi qanday?",
        ):
            res = analyze_uzbek_query(q)
            self.assertNotEqual(res["intent"], "general_chat", f"False smalltalk for: {q} -> {res}")

        # is_multipart kept on read-only questions
        c = extract_uzbek_constraints("Bu hali savol, faylga tegma hamda tezlik va sifat farqini tushuntir")
        self.assertTrue(c["is_question_only"])
        self.assertTrue(c["is_multipart"])
        self.assertTrue(any("ko'p qismli" in s for s in c["summary_lines"]))

        # qildm -> qildim and prose-only normalization preserves fenced code
        mixed = "Salom, nma qildm?\n```js\nconst nma = 'qildm';\n```\nIwlamayapti."
        norm_mixed = normalize_colloquial_uzbek_spelling(mixed)
        self.assertIn("nima qildim?", norm_mixed)
        self.assertIn("ishlamayapti.", norm_mixed.lower())
        self.assertIn("const nma = 'qildm';", norm_mixed)

        # RAG score <= 1.0 and monotonic KB-XX ID after deleted gap
        with tempfile.TemporaryDirectory(prefix="studio_ephemeral_") as tmp:
            kb_file = os.path.join(tmp, "kb.txt")
            with open(kb_file, "w", encoding="utf-8") as f:
                f.write(
                    "=== [ID: KB-05] | [KATEGORIYA: DB] | [MAVZU: SQLite WAL rejimi] ===\n"
                    "SQLite WAL rejimi yozish va o'qishni tezlashtiradi.\n"
                )
            rag = HybridUzbekRAGEngine(kb_path=kb_file)
            ret = rag.retrieve("SQLite WAL rejimi nima?")
            for ch in ret["accepted_chunks"]:
                self.assertLessEqual(ch["hybrid_score"], 1.0)
            appended = rag.append_chunk("Algo", "Binary Search", "Ikkilik qidiruv O(log n) murakkablikka ega.")
            self.assertEqual(appended["new_id"], "KB-06")

    def test_p1_12_sql_engine_fixes(self):
        # 1. delete_knowledge_item deletes only the exact item even with duplicate title
        id1 = add_knowledge_item("Dup Title", "SQL", "dup,sql", "First distinct body A")
        id2 = add_knowledge_item("Dup Title", "SQL", "dup,sql", "Second distinct body B")
        try:
            self.assertTrue(delete_knowledge_item(id1))
            import sqlite3
            import offline_rag_db
            conn = sqlite3.connect(offline_rag_db.get_rag_db_path())
            try:
                fts_rows = conn.execute(
                    "SELECT content FROM rag_fts WHERE title = 'Dup Title'"
                ).fetchall()
                contents = [r[0] for r in fts_rows]
                self.assertNotIn("First distinct body A", contents)
                self.assertIn("Second distinct body B", contents)
            finally:
                conn.close()
        finally:
            delete_knowledge_item(id1)
            delete_knowledge_item(id2)

        # 2. search_session_chat_history retrieves newest messages beyond 400 rows
        sid = "test_history_limit_450"
        conn = get_connection()
        try:
            conn.execute("DELETE FROM chat_history WHERE session_id = ?", (sid,))
            conn.commit()
            for i in range(410):
                save_chat_message(sid, "user", f"odd_msg_{i}")
            save_chat_message(sid, "user", "oxirgi_maxfiy_kalit_411 haqida savol")
            res_hits = search_session_chat_history(sid, "oxirgi_maxfiy_kalit_411", top_k=3, exclude_recent=0)
            hits = res_hits.get("matches", []) if isinstance(res_hits, dict) else res_hits
            self.assertTrue(any("oxirgi_maxfiy_kalit_411" in h["content"] for h in hits))
        finally:
            conn.execute("DELETE FROM chat_history WHERE session_id = ?", (sid,))
            conn.commit()
            conn.close()

        # 3. restore_project_snapshot backs up current state before restoring
        proj_id = None
        try:
            p = save_project(
                title="Test Snap",
                files={"index.html": "<h1>V1</h1>"},
                session_id="test_snap_sess",
                skip_verify=True,
            )
            proj_id = p["id"]
            save_project(
                title="Test Snap",
                proj_id=proj_id,
                files={"index.html": "<h1>V2 current</h1>"},
                session_id="test_snap_sess",
                skip_verify=True,
            )
            snaps_v1 = get_project_snapshots(proj_id)
            self.assertTrue(len(snaps_v1) >= 1)
            v1_snap_id = snaps_v1[-1]["id"]

            restored = restore_project_snapshot(proj_id, v1_snap_id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored["files"]["index.html"], "<h1>V1</h1>")
            snaps_after = get_project_snapshots(proj_id)
            self.assertTrue(any("Tiklashdan oldingi holat" in s["label"] for s in snaps_after))
        finally:
            if proj_id is not None:
                delete_project(proj_id)
                ws_dir = os.path.join(BACKEND_DIR, "workspaces", f"proj_{proj_id}")
                shutil.rmtree(ws_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
