import asyncio
import json
import os
import sys
import unittest
from types import SimpleNamespace

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app as app_mod  # noqa: E402
import code_verifier as cv  # noqa: E402
import pipeline_router as pr  # noqa: E402
import sql_engine  # noqa: E402
import workspace_context as wc  # noqa: E402


class _SeqMockLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.prompts = []

    def create_completion(self, prompt="", stream=True, **kwargs):
        self.prompts.append(prompt)
        idx = min(len(self.prompts) - 1, len(self._responses) - 1)
        text = self._responses[idx]

        def _gen():
            yield {"choices": [{"text": text[:20], "finish_reason": None}]}
            if text[20:]:
                yield {"choices": [{"text": text[20:], "finish_reason": None}]}
            yield {"choices": [{"text": "", "finish_reason": "stop"}]}

        return _gen()

    def tokenize(self, b_text, add_bos=False):
        return [1] * max(1, len(b_text) // 4)


def _parse_sse(iterator):
    async def _collect():
        items = []
        if hasattr(iterator, "__aiter__"):
            async for ch in iterator:
                items.append(ch)
        else:
            for ch in iterator:
                items.append(ch)
        return items

    out = []
    for chunk in asyncio.run(_collect()):
        s = chunk.decode("utf-8", errors="ignore") if isinstance(chunk, bytes) else str(chunk)
        for line in s.splitlines():
            if line.startswith("data: "):
                try:
                    out.append(json.loads(line[6:]))
                except Exception:
                    pass
    return out


class TestStudioSelfAwarenessAndRouting(unittest.TestCase):
    def test_screenshot1_png_vs_svg_routes_to_knowledge_rag_even_in_empty_project(self):
        q = "Png format yaxshiroqmi yoki SVG rasm bo'yicha"
        self.assertFalse(pr.is_query_relevant_to_workspace(q, workspace_files={}))
        self.assertFalse(
            pr.is_query_relevant_to_workspace(
                q, workspace_files={"index.html": "", "app.js": "   "}
            )
        )
        decision = pr.route_user_request(
            q,
            has_workspace=True,
            has_project=True,
            has_nonempty_files=False,
        )
        self.assertEqual(decision.mode, "knowledge_rag")
        self.assertEqual(decision.tools_mode, "none")

    def test_screenshot2_image_capability_question_routes_to_self_awareness(self):
        q = "Sen rasmlarni tushuna olasanmi"
        is_meta, reason = pr.is_meta_or_self_query(q)
        self.assertTrue(is_meta)
        self.assertEqual(reason, "meta:assistant_self")
        decision = pr.route_user_request(
            q,
            has_workspace=True,
            has_project=True,
            has_nonempty_files=False,
        )
        self.assertEqual(decision.mode, "simple_chat")
        self.assertEqual(decision.tools_mode, "none")

    def test_static_prompt_studio_self_awareness_and_no_download_rule(self):
        prompt = pr.STATIC_LAYER1_SYSTEM_PROMPT
        self.assertLessEqual(len(prompt), 1850)
        self.assertIn("OCR", prompt)
        self.assertNotIn("<image_text>", prompt)
        self.assertIn("Jonli Preview", prompt)
        self.assertIn("Terminal", prompt)
        self.assertNotIn("json", prompt.lower())
        self.assertNotIn("<file", prompt.lower())
        self.assertLessEqual(len(pr.STUDIO_ENV_TOOLS_RULE), 700)
        self.assertIn("Dasturchi Studiyasi", pr.STUDIO_ENV_TOOLS_RULE)
        self.assertIn("yuklab olib oching", pr.STUDIO_ENV_TOOLS_RULE)


class TestDiagnosticsLineAccuracyAndSelectiveContext(unittest.TestCase):
    def test_inline_script_syntax_error_reports_exact_html_line(self):
        html_lines = [
            "<!DOCTYPE html>",
            "<html>",
            "<head><title>Test</title></head>",
            "<body>",
            "  <button id='go' onclick='runApp()'>Go</button>",
            "  <p>1</p>",
            "  <p>2</p>",
            "  <p>3</p>",
            "  <p>4</p>",
            "  <p>5</p>",
            "  <p>6</p>",
            "  <p>7</p>",
            "  <p>8</p>",
            "  <p>9</p>",
            "  <script>",
            "    const ok = 1;",
            "    function runApp() {",
            "      const broken = (1 + 2;",
            "    }",
            "  </script>",
            "</body>",
            "</html>",
        ]
        html = "\n".join(html_lines)
        check_res = wc.validate_html_onclick_and_js({"index.html": html})
        syn_issues = check_res.get("js_syntax_errors", [])
        self.assertTrue(syn_issues, f"Inline script syntax error topilmadi: {check_res}")
        self.assertGreaterEqual(syn_issues[0]["line"], 16)

        diag_issues = cv.diagnose_project_files({"index.html": html})
        err_diags = [d for d in diag_issues if d.get("severity") == "error"]
        self.assertTrue(err_diags, f"diagnose_project_files error topmadi: {diag_issues}")
        self.assertGreaterEqual(err_diags[0]["line"], 16)

    def test_selective_workspace_context_prioritizes_error_hints_with_focus_lines(self):
        big_lines = [f"const computedValueLine_{i} = ({i} * 2) + {i};" for i in range(1, 225)]
        big_lines[164] = "const brokenValue = ((10 + 20;"
        files = {
            "index.html": "<!DOCTYPE html><html><body><script src='app.js'></script></body></html>",
            "styles.css": "body { margin: 0; }",
            "app.js": "\n".join(big_lines),
        }
        ctx = wc.build_selective_workspace_context(
            {"title": "Test", "files": files},
            "terminalda chiqqan xatoni tuzat",
            active_file="index.html",
            error_hints=[("app.js", 165, "Sintaksis xatosi")],
        )
        self.assertIn("app.js", ctx)
        self.assertIn("165:", ctx)
        self.assertIn("brokenValue", ctx)


class TestPatchReportAndTargetedRepairLoop(unittest.TestCase):
    def test_extract_project_files_records_failed_search_mismatch(self):
        existing = {
            "index.html": "<!DOCTYPE html><html><body><h1>Salom</h1></body></html>",
            "app.js": "function greet() {\n  return 'Salom';\n}\n",
        }
        reply = (
            "```patch:app.js\n"
            "<<<<<<< SEARCH\n"
            "function nonexistentBlock() {}\n"
            "=======\n"
            "function greet() { return 'Dunyo'; }\n"
            ">>>>>>> REPLACE\n"
            "```"
        )
        report = {}
        extracted = app_mod._extract_project_files_from_reply(
            reply,
            existing_files=existing,
            allow_general_js_for_active_project=True,
            patch_report=report,
        )
        self.assertTrue(extracted is None or extracted == existing)
        self.assertEqual(len(report["applied_patches"]), 0)
        self.assertEqual(len(report["failed_patches"]), 1)
        self.assertEqual(report["failed_patches"][0]["file"], "app.js")
        self.assertEqual(report["failed_patches"][0]["reason"], "search_mismatch")

    def test_e2e_failed_patch_triggers_targeted_repair_and_updates_project(self):
        sid = "test-patch-repair-e2e-1"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj_id = None
        try:
            app_mod.delete_chat_session_completely(sid)
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            created_proj = sql_engine.save_project(
                title="Patch Test Project",
                category="web_app",
                files={
                    "index.html": "<!DOCTYPE html><html><body><h1 id='ttl'>Old</h1><script src='app.js'></script></body></html>",
                    "app.js": "function updateTitle() {\n  document.getElementById('ttl').textContent = 'Old';\n}\n",
                },
                session_id=sid,
                skip_verify=True,
            )
            proj_id = created_proj["id"]
            # Pass 1 gives a broken SEARCH block; targeted repair Pass 2 gives a valid patch!
            mock_llm = _SeqMockLLM(
                [
                    "Sarlavhani yangiladim.\n```patch:app.js\n<<<<<<< SEARCH\nfunction missingOld() {}\n=======\nfunction updateTitle() { return 1; }\n>>>>>>> REPLACE\n```",
                    "```patch:app.js\n<<<<<<< SEARCH\n  document.getElementById('ttl').textContent = 'Old';\n=======\n  document.getElementById('ttl').textContent = 'Fixed';\n>>>>>>> REPLACE\n```",
                ]
            )
            rt.llm = mock_llm

            resp = app_mod.chat_stream_completion(
                app_mod.ChatRequest(
                    message="app.js ichida sarlavhani 'Fixed' ga o'zgartir",
                    session_id=sid,
                    project_id=proj_id,
                    workspace_open=True,
                    active_file="app.js",
                    mode="standard",
                    think_mode="off",
                    client_request_id="test-repair-1",
                ),
                SimpleNamespace(headers={}),
            )
            events = _parse_sse(resp.body_iterator)
            self.assertEqual(len(mock_llm.prompts), 2, "Muvaffaqiyatsiz patch uchun 1-pass targeted repair chaqirilishi kerak")
            self.assertIn("Quyidagi SEARCH/REPLACE tahrir(lar) faylga mos kelmadi:", mock_llm.prompts[1])
            proj_events = [e for e in events if e.get("type") == "project_updated"]
            self.assertTrue(proj_events, f"project_updated eventi topilmadi: {events}")
            updated_app_js = proj_events[-1]["project"]["files"]["app.js"]
            self.assertIn("Fixed", updated_app_js)
        finally:
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            app_mod.delete_chat_session_completely(sid)
            if proj_id is not None:
                sql_engine.delete_project(proj_id)

    def test_e2e_unapplied_patch_emits_honest_warning_and_error_step(self):
        sid = "test-patch-unapplied-warn-1"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj_id = None
        try:
            app_mod.delete_chat_session_completely(sid)
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            created_proj = sql_engine.save_project(
                title="Unapplied Patch Test",
                category="web_app",
                files={
                    "index.html": "<!DOCTYPE html><html><body><h1>Keep</h1></body></html>",
                    "app.js": "const answer = 42;\n",
                },
                session_id=sid,
                skip_verify=True,
            )
            proj_id = created_proj["id"]
            # Fast mode has no retry loop, and Pass 1 has a mismatched SEARCH patch
            mock_llm = _SeqMockLLM(
                [
                    "O'zgartirdim!\n```patch:app.js\n<<<<<<< SEARCH\nconst doesNotExist = 99;\n=======\nconst answer = 100;\n>>>>>>> REPLACE\n```",
                ]
            )
            rt.llm = mock_llm

            resp = app_mod.chat_stream_completion(
                app_mod.ChatRequest(
                    message="app.js ni yangila",
                    session_id=sid,
                    project_id=proj_id,
                    workspace_open=True,
                    active_file="app.js",
                    mode="fast",
                    think_mode="off",
                    client_request_id="test-unapplied-1",
                ),
                SimpleNamespace(headers={}),
            )
            events = _parse_sse(resp.body_iterator)
            error_steps = [
                e for e in events if e.get("type") == "agent_step" and e.get("status") == "error"
            ]
            self.assertTrue(error_steps, f"Qo'llanmagan patch error step yuborishi kerak: {events}")
            notices = [
                e for e in events if e.get("type") == "workspace_notice" and e.get("level") == "warning"
            ]
            self.assertTrue(notices, f"Qo'llanmagan patch workspace_notice yuborishi kerak: {events}")
            token_text = "".join(e.get("text", "") for e in events if e.get("type") == "token")
            self.assertNotIn("⚠️", token_text)
        finally:
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            app_mod.delete_chat_session_completely(sid)
            if proj_id is not None:
                sql_engine.delete_project(proj_id)


if __name__ == "__main__":
    unittest.main()
