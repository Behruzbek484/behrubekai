"""
P0 Kodlash va Tizimli Mantiqiy Routing Regressiya Testlari:
1. "sen kimsan?" kabi meta-o'zlik, suhbat va sof arifmetik so'rovlarda:
   - catch-all RAG/web search ishlamasligi (`ephemeral_search=True` bo'lsa ham)
   - ochiq loyiha (`workspace_active=True`) suhbat yoki jonli yangilik savolini `workspace_edit` ga olib qochmasligi
   - `"sen kimsan?"` so'rovida eski `<chat_memory>` kontekstni bulg'amasligi
2. Tolerant `SEARCH/REPLACE` (Tier-3 anchor + fuzzy blok + noaniqlik himoyasi) va `replace_lines` vositasi (`AgentToolset` + `run_react_agent_loop`)
3. Yagona deterministik verifikatsiya (`validate_workspace_auto_check` + `diagnose_project_files` + `sandbox.run_command('check')`):
   - nisbiy ESM `import`/`export` shartnomasi
   - string-xavfsiz CSS izoh/qavs tekshiruvi
   - `.ts`/`.tsx`/`.jsx` sintaksis tekshiruvi
"""

import json
import os
import shutil
import sys
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import pipeline_router as pr
import workspace_context as wc
import code_verifier as cv
from sandbox import WorkspaceSandbox, WORKSPACES_ROOT
from agent_tools import AgentToolset
from react_agent import run_react_agent_loop


class TestSystemicRoutingAndNoSearchGaps(unittest.TestCase):
    def test_meta_self_conversational_and_arithmetic_never_trigger_search_or_workspace_hijack(self):
        fake_proj = {
            "id": 77,
            "title": "Todo App",
            "files": {
                "index.html": '<!DOCTYPE html><html><body><div id="app"></div></body></html>',
                "app.js": "console.log('ready');",
            },
        }
        queries = [
            "sen kimsan?",
            "o'zing haqingda aytib ber",
            "nima qila olasan?",
            "men kimman?",
            "menga biroz motivatsiya ber",
            "zerikdim, nima qilsam bo'ladi?",
            "2 + 2 necha?",
        ]
        for q in queries:
            lane, _, _ = pr.classify_knowledge_lane(q)
            self.assertEqual(lane, "direct_llm", f"Expected direct_llm for {q!r}, got {lane}")

            decision = pr.route_user_request(
                q,
                has_workspace=True,
                has_project=True,
                has_nonempty_files=True,
                explicit_use_rag=False,
            )
            self.assertEqual(decision.mode, "simple_chat", f"Workspace hijacked {q!r}: {decision}")
            self.assertFalse(decision.use_rag, f"RAG enabled for {q!r}")

            relevant = pr.is_query_relevant_to_workspace(
                q,
                session_id="project_77",
                active_proj=fake_proj,
                has_live_workspace=True,
            )
            self.assertFalse(relevant, f"Workspace false positive for {q!r}")

            need_web, reason = pr.should_trigger_live_web_search(
                q,
                rag_hits_count=0,
                route_mode=decision.mode,
                skip_rag_reason=decision.skip_rag_reason,
                knowledge_lane=lane,
            )
            self.assertFalse(need_web, f"Web search triggered for {q!r}: {reason}")

        is_meta, meta_kind = pr.is_meta_or_self_query("sen kimsan?")
        self.assertTrue(is_meta)
        self.assertEqual(meta_kind, "meta:assistant_self")

        # Jonli yangilik so'rovi ochiq loyihada ham workspace_edit ga tushmasligi kerak
        news_q = "Bugun Toshkentda ob-havo qanday?"
        self.assertFalse(
            pr.is_query_relevant_to_workspace(
                news_q,
                session_id="project_77",
                active_proj=fake_proj,
                has_live_workspace=True,
            )
        )
        news_dec = pr.route_user_request(
            news_q,
            has_workspace=True,
            has_project=True,
            has_nonempty_files=True,
        )
        self.assertEqual(news_dec.mode, "knowledge_rag")
        self.assertEqual(news_dec.knowledge_lane, "live_news")

        # Factual / encyclopedia still works cleanly
        navoiy_lane, _, _ = pr.classify_knowledge_lane("Alisher Navoiy qaysi asarlarni yozgan?")
        self.assertEqual(navoiy_lane, "general_rag")

    def test_chat_stream_sen_kimsan_with_ephemeral_search_and_project_open_skips_web_and_chat_memory(self):
        import asyncio
        from types import SimpleNamespace
        import app as backend_app

        captured_prompts = []
        web_calls = []

        class _FakeLLM:
            def tokenize(self, b, add_bos=False):
                return [1] * max(1, len(b) // 4)

            def reset(self):
                pass

            def eval(self, tokens):
                pass

            def create_completion(self, prompt, **kwargs):
                captured_prompts.append(str(prompt))
                return iter([{"choices": [{"text": "Men shaxsiy AI yordamchiman."}]}])

        fake_llm = _FakeLLM()

        def _spy_web(*args, **kwargs):
            web_calls.append((args, kwargs))
            return {"ok": True, "results": [{"title": "X", "snippet": "Y", "url": "https://x.uz"}], "web_context": "<web_context>BAD</web_context>"}

        async def _drain_stream(resp_obj):
            parts = []
            async for chunk in resp_obj.body_iterator:
                parts.append(chunk.decode("utf-8") if isinstance(chunk, (bytes, bytearray)) else str(chunk))
            return "".join(parts)

        try:
            with (
                patch.object(backend_app.runtime, "llm", fake_llm),
                patch.object(backend_app.runtime, "status", "ready"),
                patch.object(backend_app, "live_web_search", side_effect=_spy_web),
                patch.object(
                    backend_app,
                    "search_chat_fts5_memory",
                    return_value={"triggered": True, "chat_memory_block": "<chat_memory>OLD_POLLUTION</chat_memory>"},
                ),
            ):
                resp = backend_app.chat_stream_completion(
                    backend_app.ChatRequest(
                        message="sen kimsan?",
                        session_id="test_p0_sen_kimsan",
                        mode="fast",
                        ephemeral_search=True,
                        workspace_open=True,
                        workspace_files={
                            "index.html": "<!DOCTYPE html><html><body><h1>App</h1></body></html>",
                            "app.js": "console.log('hi');",
                        },
                    ),
                    SimpleNamespace(headers={}),
                )
                body_text = asyncio.run(_drain_stream(resp))

            self.assertEqual(web_calls, [], f"sen kimsan? triggered live_web_search: {web_calls}")
            self.assertTrue(captured_prompts, "Expected LLM prompt to be captured")
            last_prompt = captured_prompts[-1]
            user_part = last_prompt.split("<|im_start|>user\n", 1)[-1]
            self.assertNotIn("<web_context>", user_part)
            self.assertNotIn("Dasturchi Studiyasi", last_prompt)
            self.assertNotIn("OLD_POLLUTION", last_prompt)
            self.assertNotIn("ephemeral_search_info", body_text)
            self.assertIn("Men shaxsiy AI yordamchiman", body_text)
        finally:
            try:
                backend_app.clear_chat_history("test_p0_sen_kimsan")
            except Exception:
                pass


class TestTolerantPatchAndReplaceLines(unittest.TestCase):
    def setUp(self):
        self.ws_key = "unit_test_p0_replace_lines"
        self.sandbox = WorkspaceSandbox(
            self.ws_key,
            initial_files={
                "index.html": '<!DOCTYPE html><html><body><div id="count">0</div><script type="module" src="app.js"></script></body></html>',
                "math.js": "export function add(a, b) {\n  return a + b;\n}\n",
                "app.js": (
                    "import { add } from './math.js';\n"
                    "function render() {\n"
                    "    const el = document.getElementById('count');\n"
                    "    const val = add(2, 3);\n"
                    "    if (el) el.textContent = String(val);\n"
                    "}\n"
                    "render();\n"
                ),
            },
        )
        self.toolset = AgentToolset(self.sandbox)

    def tearDown(self):
        if os.path.isdir(self.sandbox.root_dir) and self.sandbox.root_dir.startswith(WORKSPACES_ROOT + os.sep):
            shutil.rmtree(self.sandbox.root_dir, ignore_errors=True)

    def test_fuzzy_anchored_patch_and_ambiguity_guard(self):
        src = (
            "function calcTotal(items) {\n"
            "  let total = 0;\n"
            "  for (const item of items) {\n"
            "    total += item.price;\n"
            "  }\n"
            "  return total;\n"
            "}\n"
        )
        # First & last anchor lines match, middle line has slight whitespace/var difference
        patch_block = (
            "<<<<<<< SEARCH\n"
            "function calcTotal(items) {\n"
            "  let total = 0;\n"
            "  for (const x of items) {\n"
            "    total += x.price;\n"
            "  }\n"
            "  return total;\n"
            "}\n"
            "=======\n"
            "function calcTotal(items) {\n"
            "  return items.reduce((sum, item) => sum + item.price, 0);\n"
            "}\n"
            ">>>>>>> REPLACE"
        )
        patched, ok_patch, applied_cnt = wc.apply_search_replace_patches(src, patch_block)
        self.assertTrue(ok_patch)
        self.assertEqual(applied_cnt, 1)
        self.assertIn("items.reduce", patched)

        # Ambiguity guard: two nearly identical blocks must NOT fuzzy-patch silently
        ambig_src = (
            "function a() {\n"
            "  const x = 1;\n"
            "  const y = 2;\n"
            "  return x + y;\n"
            "}\n"
            "function b() {\n"
            "  const x = 1;\n"
            "  const y = 2;\n"
            "  return x + y;\n"
            "}\n"
        )
        ambig_patch = (
            "<<<<<<< SEARCH\n"
            "  const x = 1;\n"
            "  const y = 999;\n"
            "  return x + y;\n"
            "=======\n"
            "  return 42;\n"
            ">>>>>>> REPLACE"
        )
        _, ok_amb, applied_amb = wc.apply_search_replace_patches(ambig_src, ambig_patch)
        self.assertFalse(ok_amb)
        self.assertEqual(applied_amb, 0)

    def test_replace_lines_tool_and_react_loop(self):
        # Direct unit helper: returns (updated_text, ok, err_msg)
        res_txt, ok_edit, err_edit = wc.apply_line_range_edit(
            "a\nb\nc\nd\n",
            2,
            3,
            "b2\nc2",
        )
        self.assertTrue(ok_edit, err_edit)
        self.assertEqual(res_txt, "a\nb2\nc2\nd\n")

        # ReAct loop uses replace_lines -> run_terminal(check) -> finish_task
        scripted = [
            '<tool_call>\n{"name": "replace_lines", "arguments": {"path": "math.js", "start_line": 2, "end_line": 2, "content": "  return a + b + 1;"}}\n</tool_call>',
            '<tool_call>\n{"name": "run_terminal", "arguments": {"command": "check"}}\n</tool_call>',
            '<tool_call>\n{"name": "finish_task", "arguments": {"summary": "math.js 2-qator yangilandi."}}\n</tool_call>',
        ]
        idx = {"i": 0}

        def _fake_llm(msgs, max_tok, temp):
            i = idx["i"]
            idx["i"] += 1
            return scripted[min(i, len(scripted) - 1)], "stop"

        persisted = []
        gen = run_react_agent_loop(
            llm_generate_fn=_fake_llm,
            base_messages=[
                {"role": "system", "content": "Yordamchi."},
                {"role": "user", "content": "math.js 2-qatorga + 1 qo'sh."},
            ],
            toolset=self.toolset,
            user_intent_anchor="math.js 2-qatorga + 1 qo'sh.",
            max_steps=4,
            on_persist_workspace=lambda files: persisted.append(dict(files)) or {"id": 1, "files": files},
        )
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            res = stop.value

        self.assertTrue(res["mutated"])
        self.assertIn("return a + b + 1;", self.sandbox.files["math.js"])
        self.assertEqual(len(persisted), 1)


class TestCrossFileContractsAndCssTsChecks(unittest.TestCase):
    def test_esm_imports_css_strings_and_ts_validation(self):
        # Valid multi-file ESM + CSS containing braces inside string
        valid_files = {
            "index.html": '<!DOCTYPE html><html><head><link rel="stylesheet" href="styles.css"></head><body><div id="out"></div><script type="module" src="main.js"></script></body></html>',
            "styles.css": 'body { margin: 0; }\n.badge::before { content: "{ok}"; }\n',
            "utils.js": "export function formatSum(n) { return String(n); }\nexport const VERSION = 1;\n",
            "main.js": "import { formatSum } from './utils.js';\ndocument.getElementById('out').textContent = formatSum(5);\n",
        }
        chk_ok = wc.validate_workspace_auto_check(valid_files)
        self.assertTrue(chk_ok["ok"], chk_ok["diagnostics"])
        self.assertEqual(cv.diagnose_project_files(valid_files, sandbox_mode=True), [])

        # Broken ESM symbol + missing relative file + unclosed CSS brace + broken TSX
        broken_files = {
            "index.html": '<!DOCTYPE html><html><body><div id="out"></div></body></html>',
            "styles.css": "body { color: red;\n",
            "utils.js": "export function realFn() { return 1; }\n",
            "main.js": (
                "import { missingFn } from './utils.js';\n"
                "import { nope } from './no_such_file.js';\n"
                "console.log(missingFn(), nope);\n"
            ),
            "widget.tsx": "export const Widget = () => <div><span></div>;\n",
        }
        chk_bad = wc.validate_workspace_auto_check(broken_files)
        self.assertFalse(chk_bad["ok"])
        msgs = "\n".join(d["message"] for d in chk_bad["diagnostics"])
        sources = {d["source"] for d in chk_bad["diagnostics"]}
        self.assertIn("IMPORT", sources)
        self.assertIn("CSS", sources)
        self.assertIn("TS", sources)
        self.assertIn("missingFn", msgs)
        self.assertIn("no_such_file.js", msgs)

        diags = cv.diagnose_project_files(broken_files, sandbox_mode=True)
        diag_sources = {d["source"] for d in diags}
        self.assertIn("IMPORT", diag_sources)
        self.assertIn("CSS", diag_sources)
        self.assertIn("TypeScript", diag_sources)


if __name__ == "__main__":
    unittest.main()
