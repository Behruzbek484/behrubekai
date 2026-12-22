import io
import os
import sys
import tempfile
import unittest
import zipfile

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import chat_memory
import code_verifier
import rag_engine
import sql_engine


class TestChatMemoryChain(unittest.TestCase):
    def test_smart_history_preserves_repeated_short_user_turns(self):
        prior = [
            {"role": "user", "content": "Mening ismim Sardor, Python dasturchiman."},
            {"role": "assistant", "content": "Salom Sardor! Qanday yordam beray?"},
            {"role": "user", "content": "ha"},
            {"role": "assistant", "content": "Birinchi qadam: virtual muhit yarating."},
            {"role": "user", "content": "Keyingi qadam nima?"},
            {"role": "assistant", "content": "Ikkinchi qadam: FastAPI o'rnating."},
        ]
        selected = chat_memory.build_smart_chat_history(
            prior_turns=prior,
            current_user_query="ha",
            max_window_turns=16,
            max_history_chars=9600,
        )
        self.assertEqual(len(selected), 6)
        self.assertEqual([m["role"] for m in selected], ["user", "assistant"] * 3)
        self.assertEqual(selected[2]["content"], "ha")
        self.assertEqual(selected[3]["content"], "Birinchi qadam: virtual muhit yarating.")

    def test_smart_history_merges_consecutive_same_role_and_evicts_pairwise(self):
        prior = []
        for i in range(12):
            prior.append({"role": "user", "content": f"Savol {i}: " + ("a" * 300)})
            prior.append({"role": "assistant", "content": f"Javob {i}: " + ("b" * 300)})

        selected = chat_memory.build_smart_chat_history(
            prior_turns=prior,
            current_user_query="Yangi savol",
            max_window_turns=16,
            max_history_chars=2500,
        )
        self.assertGreaterEqual(len(selected), 2)
        self.assertEqual(selected[0]["role"], "user")
        for idx in range(1, len(selected)):
            self.assertNotEqual(selected[idx]["role"], selected[idx - 1]["role"])

    def test_structured_memory_extracts_profile_pins_and_revocations(self):
        rows = [
            {"role": "user", "content": "Salom, mening ismim Jasur. Men backend dasturchiman."},
            {"role": "assistant", "content": "Salom Jasur!"},
            {"role": "user", "content": "Meni ustoz deb chaqir va eslab qol: har doim qisqa yoz."},
            {"role": "assistant", "content": "Tushundim, ustoz."},
            {"role": "user", "content": "Endi bunday chaqirma, oddiy ismim bilan ayt."},
            {"role": "assistant", "content": "Xo'p Jasur."},
            {"role": "user", "content": "Meni do'st deb chaqirsang bo'ladi."},
            {"role": "assistant", "content": "Xo'p do'st!"},
        ]
        mem = chat_memory.extract_structured_session_memory(rows)
        profile_text = " ".join(mem["user_profile"])
        self.assertIn("Jasur", profile_text)
        self.assertTrue(
            any("qisqa yoz" in p.lower() for p in mem["pinned_facts"] + mem["preferences"])
        )
        self.assertTrue(mem["has_persistent_directives"])
        self.assertFalse(any("ustoz deb" in p.lower() for p in mem["preferences"]))
        self.assertTrue(any("do'st deb chaqirsang" in p.lower() for p in mem["preferences"]))

    def test_recall_handles_chronological_start_and_overview_queries(self):
        rows = [
            {"role": "user", "content": "Mening ismim Dilshod, React loyihasi qilmoqchiman."},
            {"role": "assistant", "content": "Salom Dilshod! React loyihangizga yordam beraman."},
            {"role": "user", "content": "Tailwind CSS ham qo'shaylik."},
            {"role": "assistant", "content": "Albatta, Tailwind qulay."},
            {"role": "user", "content": "Endi tugma rangini ko'k qil."},
            {"role": "assistant", "content": "Tugma ko'k rangga o'zgartirildi."},
        ]
        start_res = chat_memory.search_history_rows_for_recall(
            rows=rows,
            query="boshida nima degandim?",
            top_k=3,
            exclude_recent=0,
        )
        start_hits = start_res["matches"]
        self.assertGreaterEqual(len(start_hits), 1)
        self.assertIn("Dilshod", start_hits[0]["content"])

        overview_res = chat_memory.search_history_rows_for_recall(
            rows=rows,
            query="nima haqida gaplashdik?",
            top_k=4,
            exclude_recent=0,
        )
        self.assertGreaterEqual(len(overview_res["matches"]), 2)

        structured = chat_memory.extract_structured_session_memory(rows)
        block = chat_memory.build_unified_memory_block(
            structured_memory=structured,
            recalled_matches=start_hits,
            has_evicted_turns=False,
            explicit_recall=True,
        )
        self.assertIn("<conversation_memory>", block)
        self.assertIn("Dilshod", block)


class TestSqlRagAndVerifierFixes(unittest.TestCase):
    def test_combine_files_for_preview_case_insensitive_tags(self):
        html = "<HTML><HEAD><TITLE>T</TITLE></HEAD><BODY>Hi</BODY></HTML>"
        out = sql_engine.combine_files_for_preview(
            {"index.html": html, "style.css": "body{color:red}", "app.js": "console.log(1)"}
        )
        self.assertIn("<style>\nbody{color:red}\n</style>\n</head>", out.lower())
        self.assertIn("<script>\nconsole.log(1)\n</script>\n</body>", out.lower())

    def test_sql_project_migration_zip_and_kb_sync(self):
        orig_db = sql_engine.DB_PATH
        with tempfile.TemporaryDirectory() as tmpdir:
            sql_engine.DB_PATH = os.path.join(tmpdir, "test_studio.db")
            try:
                sql_engine.init_db()
                sid = "chat-mig-1"
                sql_engine.save_chat_message(sid, "user", "Mening ismim Aziz. Eslab qol: dark theme yoqadi.")
                sql_engine.save_chat_message(sid, "assistant", "Salom Aziz, eslab qoldim!")
                hist = sql_engine.get_chat_history(sid)
                sql_engine.update_and_get_session_memory_structured(sid, hist)

                proj = sql_engine.save_project(
                    title="Aziz App",
                    category="web_app",
                    files={
                        "index.html": "<h1>Aziz</h1>",
                        "../../etc/passwd": "bad",
                        "/abs/evil.js": "bad2",
                        "src/app.js": "console.log('ok');",
                    },
                    session_id=sid,
                )
                proj_sid = f"project_{proj['id']}"
                migrated_msgs = sql_engine.get_chat_history(proj_sid)
                self.assertEqual(len(migrated_msgs), 2)
                migrated_mem = sql_engine.update_and_get_session_memory_structured(proj_sid, migrated_msgs)
                self.assertIn("Aziz", " ".join(migrated_mem["user_profile"]))

                # ZIP path traversal sanitization check
                zip_res = sql_engine.build_project_zip_bytes(proj["id"])
                self.assertIsNotNone(zip_res)
                _zname, raw_zip = zip_res
                with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                    names = zf.namelist()
                self.assertIn("aziz_app/index.html", names)
                self.assertIn("aziz_app/src/app.js", names)
                self.assertFalse(any(".." in n or n.startswith("/") or "passwd" in n or "evil.js" in n for n in names))

                # Knowledge item add + delete returns dict for RAG sync
                item_id = sql_engine.add_knowledge_item("TestTitle", "Docs", "test,doc", "Body text")
                deleted = sql_engine.delete_knowledge_item(item_id)
                self.assertIsInstance(deleted, dict)
                self.assertEqual(deleted["title"], "TestTitle")
            finally:
                sql_engine.DB_PATH = orig_db

    def test_rag_remove_chunks_by_title(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            kb_file = os.path.join(tmpdir, "kb.txt")
            rag = rag_engine.HybridUzbekRAGEngine(kb_path=kb_file)
            rag.append_chunk("Docs", "AlphaDoc", "Alpha unique content 12345")
            rag.append_chunk("Docs", "BetaDoc", "Beta unique content 67890")
            self.assertGreaterEqual(len(rag.chunks), 2)

            res = rag.remove_chunks_by_title("AlphaDoc", "Docs")
            self.assertEqual(res["removed"], 1)
            titles_left = [c["title"] for c in rag.chunks]
            self.assertNotIn("AlphaDoc", titles_left)
            self.assertIn("BetaDoc", titles_left)

    def test_code_verifier_ignores_forbidden_words_in_comments_and_strings(self):
        js_safe = '// Do not call process.exit here\nconst msg = "avoid child_process";\nconsole.log(msg);'
        self.assertFalse(code_verifier._has_forbidden_js_ops(js_safe))
        res_js = code_verifier.trace_nodejs_code(js_safe)
        self.assertIsNotNone(res_js)
        self.assertTrue(res_js["ok"])
        self.assertEqual(res_js["logs"], ["avoid child_process"])

        self.assertTrue(code_verifier._has_forbidden_js_ops("process.exit(1);"))
        self.assertTrue(code_verifier._has_forbidden_js_ops("const cp = require('child_process');"))

        py_safe = '# avoid open()\nprint("use open(file) carefully")'
        res_py = code_verifier.trace_python_code(py_safe)
        self.assertIsNotNone(res_py)
        self.assertTrue(res_py["ok"])
        self.assertIn("use open(file) carefully", res_py["stdout"])

        dep_report = code_verifier.inspect_project_dependencies(
            {
                "app.js": "import {\n  foo,\n  bar\n} from 'nonexistent_pkg_xyz_test';\n",
                "main.py": "import math, nonexistent_py_pkg_xyz_test\n",
            }
        )
        missing_pkgs = {m["package"] for m in dep_report["missing"]}
        self.assertIn("nonexistent_pkg_xyz_test", missing_pkgs)
        self.assertIn("nonexistent_py_pkg_xyz_test", missing_pkgs)


if __name__ == "__main__":
    unittest.main()
