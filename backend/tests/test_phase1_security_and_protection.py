"""
1-bosqich (Xavfsizlik va Fayllarni Himoyalash) kompleks unit va integratsiya testlari:
1. Node.js ESM Sandbox himoyasi (CJS, static/dynamic ESM, fetch/WebSocket, binding/dlopen, fail-closed, ruxsat etilgan amallar)
2. Mavjud fayllarni himoyalash (dublikat/ambiguous SEARCH/REPLACE, atomiklik, length/cancel/unclosed bloklash, katta fayl himoyasi, snapshot rollback, read_file olib tashlanishi)
3. Post-Save Repair lock va cancellation (bounded <=2.5s timeout, Stop, preemption, exception cleanup)
"""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Dict, Optional
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app as app_mod
import sandbox_guard as sg
import sql_engine
import workspace_context as wc
from agent_tools import AgentToolset
from sandbox import WorkspaceSandbox, WORKSPACES_ROOT


def _collect_sse_events(async_gen):
    async def _drain():
        events = []
        async for chunk in async_gen:
            if not isinstance(chunk, str):
                continue
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    try:
                        events.append(json.loads(line[6:]))
                    except Exception:
                        pass
        return events

    return asyncio.run(_drain())


class TestPhase1NodeEsmSandbox(unittest.TestCase):
    def setUp(self):
        if not shutil.which("node"):
            self.skipTest("Node.js topilmadi")
        self.sb = WorkspaceSandbox(
            "phase1_esm_sandbox_test",
            {
                "cjs_http.js": 'const h = require("node:http"); console.log("LEAK", typeof h);',
                "cjs_http_bare.js": 'const h = require("http"); console.log("LEAK", typeof h);',
                "esm_http.mjs": 'import http from "node:http"; console.log("LEAK", typeof http);',
                "esm_dns.mjs": 'import { lookup } from "node:dns/promises"; console.log("LEAK", typeof lookup);',
                "dyn_net.js": (
                    'import("node:net")'
                    '.then(m => console.log("LEAK", typeof m))'
                    '.catch(e => { console.error("BLOCKED:", e.message); process.exit(1); });'
                ),
                "dyn_child.mjs": (
                    'const cp = await import("node:child_process"); console.log("LEAK", typeof cp);'
                ),
                "dyn_worker.mjs": (
                    'const wt = await import("node:worker_threads"); console.log("LEAK", typeof wt);'
                ),
                "dyn_tls_query.mjs": (
                    'const tls = await import("node:tls?bypass=1"); console.log("LEAK", typeof tls);'
                ),
                "fetch_block.mjs": (
                    'try { await fetch("http://127.0.0.1:9"); console.log("LEAK"); }'
                    ' catch (e) { console.error("BLOCKED:", e.message); process.exit(1); }'
                ),
                "ws_block.mjs": (
                    'try { new WebSocket("ws://127.0.0.1:9"); console.log("LEAK"); }'
                    ' catch (e) { console.error("BLOCKED:", e.message); process.exit(1); }'
                ),
                "builtin_block.js": (
                    'const h = process.getBuiltinModule("node:https"); console.log("LEAK", typeof h);'
                ),
                "binding_block.js": (
                    'const b = process.binding("tcp_wrap"); console.log("LEAK", typeof b);'
                ),
                "allowed_app.mjs": (
                    'import fs from "node:fs";\n'
                    'fs.writeFileSync("sample.txt", "salom-sandbox");\n'
                    'const content = fs.readFileSync("sample.txt", "utf8");\n'
                    'console.log("OK", Math.sqrt(81), content);\n'
                ),
                "allowed.test.mjs": (
                    'import test from "node:test";\n'
                    'import assert from "node:assert/strict";\n'
                    'test("math works inside sandbox", () => {\n'
                    '  assert.equal(6 * 7, 42);\n'
                    '});\n'
                ),
            },
        )

    def tearDown(self):
        if os.path.isdir(self.sb.root_dir) and self.sb.root_dir.startswith(WORKSPACES_ROOT + os.sep):
            shutil.rmtree(self.sb.root_dir, ignore_errors=True)

    def test_blocks_cjs_esm_dynamic_network_and_process_modules(self):
        blocked_files = (
            "cjs_http.js",
            "cjs_http_bare.js",
            "esm_http.mjs",
            "esm_dns.mjs",
            "dyn_net.js",
            "dyn_child.mjs",
            "dyn_worker.mjs",
            "dyn_tls_query.mjs",
            "fetch_block.mjs",
            "ws_block.mjs",
            "builtin_block.js",
            "binding_block.js",
        )
        for fname in blocked_files:
            res = self.sb.run_command(f"node {fname}")
            self.assertFalse(res["ok"], f"{fname} bloklanishi kerak edi: {res}")
            self.assertNotIn("LEAK", res.get("output", ""), f"{fname} sizib chiqdi: {res}")
            self.assertIn("Sandbox xavfsizlik cheklovi", res.get("error", ""), f"{fname} xatosi: {res}")

    def test_allows_safe_js_workspace_fs_and_node_test(self):
        res_app = self.sb.run_command("node allowed_app.mjs")
        self.assertTrue(res_app["ok"], res_app)
        self.assertIn("OK 9 salom-sandbox", res_app["output"])

        res_test = self.sb.run_command("test allowed.test.mjs")
        self.assertTrue(res_test["ok"], res_test)
        self.assertIn("pass 1", res_test["output"])

    def test_esm_guard_is_fail_closed_when_hook_api_unavailable(self):
        _, guard_path = sg._ensure_guard_files()
        with tempfile.TemporaryDirectory(prefix="phase1_fc_") as tmp_dir:
            shim_path = os.path.join(tmp_dir, "disable_hooks_and_load_guard.cjs")
            with open(shim_path, "w", encoding="utf-8") as f:
                f.write(
                    'const Module = require("module");\n'
                    'Module.registerHooks = undefined;\n'
                    'Module.register = undefined;\n'
                    f'require({json.dumps(guard_path)});\n'
                    'console.log("SHOULD_NOT_RUN");\n'
                )
            proc = subprocess.run(
                ["node", shim_path],
                capture_output=True,
                text=True,
                timeout=5.0,
                cwd=tmp_dir,
            )
            self.assertNotEqual(proc.returncode, 0, "Hook registratsiyasi muvaffaqiyatsiz bo'lganda fail-closed chiqishi shart")
            self.assertNotIn("SHOULD_NOT_RUN", proc.stdout)
            self.assertIn("Node ESM himoya hooklarini o'rnatib bo'lmadi", proc.stderr)

    def test_node_esm_register_fallback_allows_workspace_and_blocks_dangerous_imports(self):
        """
        Real Node.js subprocess testi:
        1) Node 22.15+ (registerHooks) asosiy yo'lida --allow-worker QO'SHILMAYDI.
        2) Eski Node fallback yo'lida (Module.registerHooks = undefined, Module.register + --allow-worker):
           - ruxsat etilgan workspace ESM skripti (sandbox ichida node:fs) muvaffaqiyatli ishlaydi (rc=0)
           - node:http, dns/promises?q=1, worker_threads (ESM/CJS/dynamic/builtin/binding),
             Module.register(), tashqi node:fs va fetch barchasi bloklanadi (rc!=0).
        """
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node binary topilmadi")

        sb = WorkspaceSandbox("phase1_esm_fallback_real", {})
        try:
            detected_mode = sg.get_node_esm_hook_mode(node_bin)
            primary_cmd = sg.build_confined_node_cmd(node_bin, sb.root_dir, os.path.join(sb.root_dir, "ok.mjs"))
            if detected_mode == "registerHooks":
                self.assertNotIn("--allow-worker", primary_cmd)

            with patch.object(sg, "get_node_esm_hook_mode", return_value="register"):
                fb_cmd_preview = sg.build_confined_node_cmd(node_bin, sb.root_dir, os.path.join(sb.root_dir, "ok.mjs"))
                if sg.get_node_permission_flag(node_bin):
                    self.assertIn("--allow-worker", fb_cmd_preview)

            _, guard_path = sg._ensure_guard_files()
            guard_real = os.path.realpath(guard_path)
            esm_hook_real = os.path.realpath(os.path.join(os.path.dirname(guard_real), "node_esm_hook.mjs"))
            abs_root = os.path.realpath(sb.root_dir)
            perm_flag = sg.get_node_permission_flag(node_bin)

            shim_path = os.path.join(abs_root, "_force_register_fallback.cjs")
            with open(shim_path, "w", encoding="utf-8") as sf:
                sf.write(
                    "const M = require('module');\n"
                    "Object.defineProperty(M, 'registerHooks', { value: undefined, writable: true, configurable: true });\n"
                    f"require({json.dumps(guard_real)});\n"
                )

            def _run_fb_script(filename: str, code: str):
                target = os.path.join(abs_root, filename)
                with open(target, "w", encoding="utf-8") as tf:
                    tf.write(code)
                cmd = [node_bin]
                if perm_flag:
                    cmd.extend([
                        perm_flag,
                        f"--allow-fs-read={abs_root}",
                        f"--allow-fs-read={guard_real}",
                        f"--allow-fs-read={esm_hook_real}",
                        f"--allow-fs-write={abs_root}",
                        "--allow-worker",
                    ])
                cmd.extend(["--require", shim_path, target])
                return subprocess.run(cmd, cwd=abs_root, capture_output=True, text=True, timeout=6.0)

            # A) Ruxsat etilgan workspace ESM skripti (sandbox ichida yozish va o'qish) -> rc=0
            ok_proc = _run_fb_script(
                "ok_workspace.mjs",
                (
                    "import fs from 'node:fs';\n"
                    "import path from 'node:path';\n"
                    "const f = path.join(process.cwd(), 'fb_out.txt');\n"
                    "fs.writeFileSync(f, 'fallback-ok', 'utf8');\n"
                    "console.log('OK:' + fs.readFileSync(f, 'utf8'));\n"
                ),
            )
            self.assertEqual(ok_proc.returncode, 0, f"Fallback workspace skripti ishlashi kerak: {ok_proc.stderr}")
            self.assertIn("OK:fallback-ok", ok_proc.stdout)

            # B) Taqiqlangan barcha vektorlar -> rc != 0
            blocked_cases = {
                "blk_static_http.mjs": "import http from 'node:http'; console.log(typeof http);",
                "blk_dyn_http.mjs": "await import('node:http');",
                "blk_dns_promises.mjs": "await import('dns/promises?cache=1');",
                "blk_worker_esm.mjs": "import { Worker } from 'node:worker_threads'; console.log(Worker);",
                "blk_worker_dyn.mjs": "await import('worker_threads');",
                "blk_worker_cjs.cjs": "require('node:worker_threads');",
                "blk_worker_builtin.cjs": "process.getBuiltinModule && process.getBuiltinModule('worker_threads');",
                "blk_worker_binding.cjs": "process.binding('worker');",
                "blk_worker_linked.cjs": "process._linkedBinding('worker');",
                "blk_mod_register.mjs": "import Module from 'node:module'; Module.register('data:text/javascript,export {}');",
                "blk_fetch.mjs": "await fetch('https://example.com');",
            }
            for fname, src in blocked_cases.items():
                proc = _run_fb_script(fname, src)
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                self.assertNotEqual(proc.returncode, 0, f"Fallback rejimda {fname} bloklanishi shart! Output: {combined}")

            # C) Sandboxdan tashqari node:fs o'qish ham --permission orqali bloklanadi
            if perm_flag and os.path.exists("/etc/hostname"):
                out_proc = _run_fb_script(
                    "blk_fs_outside.mjs",
                    "import fs from 'node:fs'; console.log(fs.readFileSync('/etc/hostname', 'utf8'));",
                )
                self.assertNotEqual(out_proc.returncode, 0, "Fallback rejimda tashqi /etc/hostname o'qish bloklanishi shart!")
        finally:
            shutil.rmtree(sb.root_dir, ignore_errors=True)


class TestPhase1ExistingFileProtection(unittest.TestCase):
    def test_search_replace_exact_unique_duplicate_and_atomic_rollback(self):
        # 1. Yagona aniq moslik -> muvaffaqiyatli qo'llanadi
        src_unique = "function a() {\n  return 1;\n}\nfunction b() {\n  return 2;\n}\n"
        patch_ok = "<<<<<<< SEARCH\n  return 1;\n=======\n  return 10;\n>>>>>>> REPLACE"
        err_ok = {}
        out_ok, ok_flag, cnt = wc.apply_search_replace_patches(src_unique, patch_ok, error_out=err_ok)
        self.assertTrue(ok_flag)
        self.assertEqual(cnt, 1)
        self.assertIn("return 10;", out_ok)

        # 2. Dublikat (exact Tier 1) -> rad etiladi va fayl o'zgarishsiz qoladi
        src_dup = "function a() {\n  return 0;\n}\nfunction b() {\n  return 0;\n}\n"
        patch_dup = "<<<<<<< SEARCH\n  return 0;\n=======\n  return 99;\n>>>>>>> REPLACE"
        err_dup = {}
        out_dup, ok_dup, cnt_dup = wc.apply_search_replace_patches(src_dup, patch_dup, error_out=err_dup)
        self.assertFalse(ok_dup)
        self.assertEqual(cnt_dup, 0)
        self.assertEqual(out_dup, src_dup)
        self.assertEqual(err_dup.get("reason"), "ambiguous_search")

        # 3. Dublikat (Tier 2 indentation-ignored) -> rad etiladi va fayl o'zgarishsiz qoladi
        src_dup_t2 = "if (x) {\n    doWork();\n}\nif (y) {\n  doWork();\n}\n"
        patch_dup_t2 = "<<<<<<< SEARCH\ndoWork();\n=======\ndoBetter();\n>>>>>>> REPLACE"
        err_t2 = {}
        out_t2, ok_t2, cnt_t2 = wc.apply_search_replace_patches(src_dup_t2, patch_dup_t2, error_out=err_t2)
        self.assertFalse(ok_t2)
        self.assertEqual(cnt_t2, 0)
        self.assertEqual(out_t2, src_dup_t2)
        self.assertEqual(err_t2.get("reason"), "ambiguous_search")

        # 4. Multi-hunk atomiklik: 1-hunk mos, 2-hunk topilmasa fayl umuman o'zgarmaydi
        patch_partial = (
            "<<<<<<< SEARCH\n  return 1;\n=======\n  return 100;\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\n  return 999;\n=======\n  return 200;\n>>>>>>> REPLACE"
        )
        err_partial = {}
        out_p, ok_p, cnt_p = wc.apply_search_replace_patches(src_unique, patch_partial, error_out=err_partial)
        self.assertFalse(ok_p)
        self.assertEqual(cnt_p, 0)
        self.assertEqual(out_p, src_unique)

        # 5. AgentToolset ham ambiguous_search ni aniq qaytaradi va faylni o'zgartirmaydi
        sb = WorkspaceSandbox("phase1_ambig_tool", {"app.js": src_dup})
        try:
            ts = AgentToolset(sb)
            res = ts.write_or_patch_file(path="app.js", mode="patch", search="  return 0;", replace="  return 42;")
            self.assertFalse(res["ok"])
            self.assertEqual(res.get("rejected_reason"), "ambiguous_search")
            self.assertEqual(sb.files["app.js"], src_dup)
        finally:
            shutil.rmtree(sb.root_dir, ignore_errors=True)

    def test_blocks_incomplete_cancelled_unclosed_and_large_full_overwrite(self):
        small_existing = {"app.js": "function hi() {\n  return 'old';\n}\n"}
        large_body = "\n".join(f"const line{i} = {i};" for i in range(1, 95)) + "\nfunction keepMe() { return 42; }\n"
        large_existing = {"app.js": large_body}

        # 1. finish_reason='length' / cancelled (is_incomplete_generation=True) -> mavjud fayl ustiga yozilmaydi
        rep_inc = {}
        res_inc = app_mod._extract_project_files_from_reply(
            '<file path="app.js">\nfunction hi() { return "truncated"; }\n</file>',
            existing_files=small_existing,
            require_html_for_new_project=False,
            patch_report=rep_inc,
            is_incomplete_generation=True,
        )
        self.assertIsNone(res_inc)
        self.assertEqual(rep_inc["failed_patches"][0]["reason"], "incomplete_generation_overwrite_blocked")

        # 2. Yopilmagan </file> tegi -> mavjud fayl ustiga yozilmaydi
        rep_unclosed = {}
        res_unclosed = app_mod._extract_project_files_from_reply(
            '<file path="app.js">\nfunction hi() { return "half',
            existing_files=small_existing,
            require_html_for_new_project=False,
            patch_report=rep_unclosed,
        )
        self.assertIsNone(res_unclosed)
        self.assertEqual(rep_unclosed["failed_patches"][0]["reason"], "incomplete_generation_overwrite_blocked")

        # 3. Katta mavjud fayl (>=80 qator) SEARCH/REPLACE siz to'liq almashtirilmaydi
        rep_large_block = {}
        res_large_block = app_mod._extract_project_files_from_reply(
            '<file path="app.js">\nfunction wiped() { return 1; }\n</file>',
            existing_files=large_existing,
            require_html_for_new_project=False,
            patch_report=rep_large_block,
        )
        self.assertIsNone(res_large_block)
        self.assertEqual(rep_large_block["failed_patches"][0]["reason"], "full_overwrite_blocked")

        # 4. Katta mavjud faylga SEARCH/REPLACE patch -> muvaffaqiyatli ishlaydi
        rep_large_patch = {}
        res_large_patch = app_mod._extract_project_files_from_reply(
            '<file path="app.js">\n<<<<<<< SEARCH\nfunction keepMe() { return 42; }\n=======\nfunction keepMe() { return 99; }\n>>>>>>> REPLACE\n</file>',
            existing_files=large_existing,
            require_html_for_new_project=False,
            patch_report=rep_large_patch,
        )
        self.assertIsNotNone(res_large_patch)
        self.assertIn("return 99;", res_large_patch["app.js"])
        self.assertIn("const line1 = 1;", res_large_patch["app.js"])

        # 5. Katta mavjud faylga explicit mode="overwrite" yoki allow_large_overwrite=True -> ruxsat etiladi
        res_explicit_ow = app_mod._extract_project_files_from_reply(
            '<file path="app.js" mode="overwrite">\nfunction rewritten() { return 7; }\n</file>',
            existing_files=large_existing,
            require_html_for_new_project=False,
        )
        self.assertIsNotNone(res_explicit_ow)
        self.assertIn("function rewritten()", res_explicit_ow["app.js"])

        self.assertTrue(app_mod._user_requested_full_rewrite("app.js faylini to'liq qayta yoz"))
        self.assertFalse(app_mod._user_requested_full_rewrite("tugma rangini yashil qil"))
        res_user_ow = app_mod._extract_project_files_from_reply(
            '<file path="app.js">\nfunction rewrittenByUser() { return 8; }\n</file>',
            existing_files=large_existing,
            require_html_for_new_project=False,
            allow_large_overwrite=True,
        )
        self.assertIsNotNone(res_user_ow)
        self.assertIn("rewrittenByUser", res_user_ow["app.js"])

        # 6. Yangi fayl yaratish va kichik mavjud faylni normal tahrirlash ishlayveradi
        res_new = app_mod._extract_project_files_from_reply(
            '<file path="utils.js">\nexport const add = (a, b) => a + b;\n</file>',
            existing_files=large_existing,
            require_html_for_new_project=False,
        )
        self.assertIsNotNone(res_new)
        self.assertIn("utils.js", res_new)
        self.assertEqual(res_new["app.js"], large_body)

        res_small = app_mod._extract_project_files_from_reply(
            '<file path="app.js">\nfunction hi() {\n  return "updated";\n}\n</file>',
            existing_files=small_existing,
            require_html_for_new_project=False,
        )
        self.assertIsNotNone(res_small)
        self.assertIn('"updated"', res_small["app.js"])

    def test_tool_call_duplicate_search_rejected_and_symbol_preview_has_no_read_file(self):
        dup_files = {"app.js": "const a = 1;\nconst b = 1;\n"}
        reply_tc = (
            '<tool_call>\n'
            '{"name": "write_or_patch_file", "arguments": {"path": "app.js", "search": "= 1;", "replace": "= 2;"}}\n'
            '</tool_call>'
        )
        rep = {}
        out = app_mod._extract_project_files_from_reply(
            reply_tc,
            existing_files=dup_files,
            require_html_for_new_project=False,
            patch_report=rep,
        )
        self.assertIsNone(out)
        self.assertEqual(rep["failed_patches"][0]["reason"], "ambiguous_search")

        # format_symbol_first_preview mavjud bo'lmagan read_file ni tavsiya qilmasligi shart
        big_js = "\n".join(f"const item{i} = {i};" for i in range(1, 140)) + "\nfunction targetFn() { return 1; }\n"
        preview = wc.format_symbol_first_preview("app.js", "js", big_js, limit=900, query_low="targetFn ni tuzat")
        self.assertNotIn("read_file", preview)

    def test_save_project_creates_pre_edit_snapshot_for_rollback(self):
        sid = "phase1-snapshot-rollback-sid"
        proj_id = None
        try:
            p1 = sql_engine.save_project(
                title="Snapshot Guard Demo",
                category="web_app",
                files={"index.html": "<!doctype html><html><body><h1>V1</h1></body></html>"},
                session_id=sid,
                skip_verify=True,
            )
            proj_id = p1["id"]
            sql_engine.save_project(
                title="Snapshot Guard Demo",
                category="web_app",
                proj_id=proj_id,
                files={"index.html": "<!doctype html><html><body><h1>V2</h1></body></html>"},
                session_id=sid,
                skip_verify=True,
            )
            snaps = sql_engine.get_project_snapshots(proj_id, include_files=True)
            self.assertGreaterEqual(len(snaps), 1)
            self.assertIn("<h1>V1</h1>", snaps[0]["files"]["index.html"])
            restored = sql_engine.restore_project_snapshot(proj_id, snaps[0]["id"])
            self.assertIsNotNone(restored)
            self.assertIn("<h1>V1</h1>", restored["files"]["index.html"])
        finally:
            if proj_id:
                sql_engine.delete_project(proj_id)
            app_mod.delete_chat_session_completely(sid)

    def test_agent_toolset_blocks_large_file_overwrite_and_allows_patch_multi_edit_replace_lines(self):
        large_lines_body = (
            "\n".join(f"const item{i} = {i};" for i in range(1, 90))
            + "\nfunction keepLogic() {\n  return 42;\n}\n"
        )
        large_chars_body = "const payload = '" + ("x" * 2900) + "';\n"
        sb = WorkspaceSandbox(
            "phase1_agent_large_guard",
            {
                "app.js": large_lines_body,
                "bundle.js": large_chars_body,
            },
        )
        try:
            ts = AgentToolset(sb, allow_file_mutations=True)

            # 1. mode='write' katta mavjud faylni (>=80 qator) jimjit almashtira olmaydi
            res_block = ts.write_or_patch_file("app.js", mode="write", content="console.log('wiped');\n")
            self.assertFalse(res_block["ok"])
            self.assertEqual(res_block.get("rejected_reason"), "full_overwrite_blocked")
            self.assertEqual(sb.files["app.js"], large_lines_body)

            # 2. Fayl nomini katta/kichik harf yoki ./ bilan o'zgartirib ham chetlab o'tib bo'lmaydi
            res_case = ts.write_or_patch_file("./APP.JS", mode="write", content="console.log('case bypass');\n")
            self.assertFalse(res_case["ok"])
            self.assertEqual(res_case.get("rejected_reason"), "full_overwrite_blocked")

            # 3. 1 qatorli lekin >=2800 belgili fayl ham himoyalangan (hajm hiylasi ishlamaydi)
            res_chars = ts.write_or_patch_file("bundle.js", mode="write", content="const payload = 'tiny';\n")
            self.assertFalse(res_chars["ok"])
            self.assertEqual(res_chars.get("rejected_reason"), "full_overwrite_blocked")
            self.assertEqual(sb.files["bundle.js"], large_chars_body)

            # 4. execute() orqali ishonchsiz model argumenti ('mode':'overwrite'/'overwrite':True) bilan chetlab o'tib bo'lmaydi
            res_exec = ts.execute(
                "write_or_patch_file",
                {"path": "app.js", "mode": "overwrite", "overwrite": True, "content": "console.log('bypass');\n"},
            )
            self.assertFalse(res_exec["ok"])
            self.assertEqual(res_exec.get("rejected_reason"), "full_overwrite_blocked")
            self.assertEqual(sb.files["app.js"], large_lines_body)

            # 5. Yangi fayl yaratish erkin ishlaydi
            res_new = ts.write_or_patch_file("helper.js", mode="write", content="export const add = (a, b) => a + b;\n")
            self.assertTrue(res_new["ok"], res_new.get("error"))

            # 6. Katta faylda mode='patch' ishlaydi va boshqa qatorlarni saqlab qoladi
            res_patch = ts.write_or_patch_file(
                "app.js",
                mode="patch",
                search="  return 42;",
                replace="  return 99;",
            )
            self.assertTrue(res_patch["ok"], res_patch.get("error"))
            self.assertIn("return 99;", sb.files["app.js"])
            self.assertIn("const item1 = 1;", sb.files["app.js"])

            # 7. Katta faylda multi_edit ishlaydi
            res_me = ts.multi_edit(
                "app.js",
                [
                    {"search": "const item1 = 1;", "replace": "const item1 = 101;"},
                    {"search": "const item2 = 2;", "replace": "const item2 = 202;"},
                ],
            )
            self.assertTrue(res_me["ok"], res_me.get("error"))
            self.assertIn("const item1 = 101;", sb.files["app.js"])
            self.assertIn("const item2 = 202;", sb.files["app.js"])

            # 8. Katta faylda replace_lines ishlaydi
            res_rl = ts.replace_lines("app.js", 3, 3, "const item3 = 303;")
            self.assertTrue(res_rl["ok"], res_rl.get("error"))
            self.assertIn("const item3 = 303;", sb.files["app.js"])

            # 9. Faqat aniq va tekshiriladigan ruxsat bilan to'liq qayta yozishga ruxsat beriladi
            ts_auth = AgentToolset(sb, allow_file_mutations=True, allow_large_overwrite=True)
            res_auth = ts_auth.write_or_patch_file("app.js", mode="write", content="export const clean = true;\n")
            self.assertTrue(res_auth["ok"], res_auth.get("error"))
            self.assertEqual(sb.files["app.js"].strip(), "export const clean = true;")
        finally:
            shutil.rmtree(sb.root_dir, ignore_errors=True)

    def test_incomplete_generation_rejects_closed_search_replace_and_tool_call_mutations(self):
        existing = {
            "app.js": "function greet() {\n  return 'saved_v1';\n}\n",
            "style.css": "body { color: #111; }\n",
        }

        # 1. finish_reason='length'/'soft_limit'/'cancelled' (is_incomplete_generation=True) ->
        #    hatto yopilgan SEARCH/REPLACE patch ham rad etiladi!
        closed_patch_reply = (
            "```patch:app.js\n"
            "<<<<<<< SEARCH\n"
            "  return 'saved_v1';\n"
            "=======\n"
            "  return 'mutated_v2';\n"
            ">>>>>>> REPLACE\n"
            "```"
        )
        rep1 = {}
        out1 = app_mod._extract_project_files_from_reply(
            closed_patch_reply,
            existing_files=existing,
            require_html_for_new_project=False,
            patch_report=rep1,
            is_incomplete_generation=True,
        )
        self.assertIsNone(out1)
        self.assertEqual(rep1["failed_patches"][0]["reason"], "incomplete_generation_overwrite_blocked")
        self.assertEqual(existing["app.js"], "function greet() {\n  return 'saved_v1';\n}\n")

        # 2. Yopilgan SEARCH/REPLACE + keyingi yopilmagan <file> tegi -> BARCHA o'zgarishlar rad etiladi
        mixed_unclosed_tag = (
            closed_patch_reply
            + '\n<file path="style.css">\nbody { color: red'
        )
        rep2 = {}
        out2 = app_mod._extract_project_files_from_reply(
            mixed_unclosed_tag,
            existing_files=existing,
            require_html_for_new_project=False,
            patch_report=rep2,
        )
        self.assertIsNone(out2)
        self.assertEqual(rep2["failed_patches"][0]["reason"], "incomplete_generation_overwrite_blocked")

        # 3. Yopilgan <file> patch + yopilmagan Markdown fence -> BARCHA o'zgarishlar rad etiladi
        mixed_unclosed_fence = (
            '<file path="app.js">\n'
            "<<<<<<< SEARCH\n"
            "  return 'saved_v1';\n"
            "=======\n"
            "  return 'mutated_v3';\n"
            ">>>>>>> REPLACE\n"
            "</file>\n"
            "```css:style.css\nbody { background: #000;"
        )
        rep3 = {}
        out3 = app_mod._extract_project_files_from_reply(
            mixed_unclosed_fence,
            existing_files=existing,
            require_html_for_new_project=False,
            patch_report=rep3,
        )
        self.assertIsNone(out3)
        self.assertEqual(rep3["failed_patches"][0]["reason"], "incomplete_generation_overwrite_blocked")

        # 4. Tugallanmagan generatsiyada yopilgan <tool_call> mutatsiyasi ham rad etiladi
        closed_tool_call_reply = (
            "<tool_call>\n"
            '{"name": "write_or_patch_file", "arguments": {"path": "app.js", "search": "saved_v1", "replace": "mutated_tc"}}\n'
            "</tool_call>"
        )
        rep4 = {}
        out4 = app_mod._extract_project_files_from_reply(
            closed_tool_call_reply,
            existing_files=existing,
            require_html_for_new_project=False,
            patch_report=rep4,
            is_incomplete_generation=True,
        )
        self.assertIsNone(out4)
        self.assertEqual(rep4["failed_patches"][0]["reason"], "incomplete_generation_overwrite_blocked")

        # 5. Yopilgan <tool_call> + yopilmagan <tool_call> -> BARCHA o'zgarishlar rad etiladi
        mixed_unclosed_tc = (
            closed_tool_call_reply
            + '\n<tool_call>\n{"name": "write_or_patch_file", "arguments": {"path": "style.css"'
        )
        rep5 = {}
        out5 = app_mod._extract_project_files_from_reply(
            mixed_unclosed_tc,
            existing_files=existing,
            require_html_for_new_project=False,
            patch_report=rep5,
        )
        self.assertIsNone(out5)
        self.assertEqual(rep5["failed_patches"][0]["reason"], "incomplete_generation_overwrite_blocked")


class _RepairLifecycleMockLLM:
    def __init__(self, calls_spec):
        self.calls_spec = list(calls_spec)
        self.call_count = 0
        self.reset_calls = 0
        self.seen_stopping_criteria = []
        self.holder_during_calls = []

    def tokenize(self, b, add_bos=True, special=True):
        return list(range(max(1, len(b) // 4)))

    def reset(self):
        self.reset_calls += 1

    def create_completion(self, *args, **kwargs):
        idx = self.call_count
        self.call_count += 1
        self.seen_stopping_criteria.append(kwargs.get("stopping_criteria"))
        self.holder_during_calls.append(app_mod.runtime._holder_sid)
        spec = self.calls_spec[min(idx, len(self.calls_spec) - 1)]
        if callable(spec):
            return spec(kwargs)
        return iter([{"choices": [{"text": str(spec), "finish_reason": "stop"}]}])


class TestPhase1PostSaveRepairLockAndCancel(unittest.TestCase):
    def _setup_project(self, sid: str):
        app_mod.delete_chat_session_completely(sid)
        proj = sql_engine.save_project(
            title="Repair Lock Project",
            category="web_app",
            files={
                "index.html": "<!DOCTYPE html><html><body><h1 id='ttl'>Old</h1><script src='app.js'></script></body></html>",
                "app.js": "function updateTitle() {\n  document.getElementById('ttl').textContent = 'Old';\n}\n",
            },
            session_id=sid,
            skip_verify=True,
        )
        return proj

    def _run_chat(
        self,
        sid: str,
        proj_id: int,
        client_req_id: str = "",
        workspace_files: Optional[Dict[str, str]] = None,
    ):
        req = app_mod.ChatRequest(
            message="app.js ichidagi updateTitle funksiyasini yangila",
            session_id=sid,
            project_id=proj_id,
            workspace_open=True,
            active_file="app.js",
            workspace_files=workspace_files,
            think_mode="off",
            mode="standard",
            client_request_id=client_req_id or None,
        )
        resp = app_mod.chat_stream_completion(req, SimpleNamespace(headers={}))
        return _collect_sse_events(resp.body_iterator)

    def test_normal_repair_sets_and_clears_lock_holder_and_passes_stopping_criteria(self):
        sid = "phase1-repair-normal"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj = None
        try:
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            proj = self._setup_project(sid)
            mock_llm = _RepairLifecycleMockLLM([
                "```patch:app.js\n<<<<<<< SEARCH\nfunction doesNotExist() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                "```patch:app.js\n<<<<<<< SEARCH\n  document.getElementById('ttl').textContent = 'Old';\n=======\n  document.getElementById('ttl').textContent = 'Repaired';\n>>>>>>> REPLACE\n```",
            ])
            rt.llm = mock_llm
            rt.status = "ready"

            events = self._run_chat(sid, proj["id"], client_req_id="req-rep-normal")
            self.assertEqual(mock_llm.call_count, 2)
            self.assertEqual(mock_llm.holder_during_calls[1], sid)
            self.assertIsNotNone(mock_llm.seen_stopping_criteria[1])
            self.assertIsNone(rt._holder_sid)
            self.assertFalse(rt.inference_lock.locked())

            saved = sql_engine.get_project_by_id(proj["id"])
            self.assertIn("Repaired", saved["files"]["app.js"])
            self.assertTrue(any(ev.get("type") == "done" for ev in events))
        finally:
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            if proj:
                sql_engine.delete_project(proj["id"])
            app_mod.delete_chat_session_completely(sid)

    def test_repair_lock_timeout_bounded_under_3s_and_does_not_preempt(self):
        sid = "phase1-repair-busy"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj = None
        lock_held = threading.Event()
        release_lock = threading.Event()
        waiter_started = threading.Event()
        other_sid = "phase1-other-active-session"
        other_req_id, other_epoch = rt.start_session_request(other_sid, client_request_id="other-req-1")

        def _hold_after_pass1(kwargs):
            # Pass 1 hali lock ni ushlab turganda boshqa oqim lock navbatida turadi;
            # Pass 1 lock ni bo'shatishi bilanoq darhol lock ni egallaydi.
            def _grab():
                waiter_started.set()
                if rt.inference_lock.acquire(timeout=3.0):
                    rt.set_lock_holder(other_sid, other_req_id, other_epoch)
                    lock_held.set()
                    release_lock.wait(timeout=5.0)
                    rt.clear_lock_holder()
                    rt.inference_lock.release()

            threading.Thread(target=_grab, daemon=True).start()
            waiter_started.wait(timeout=1.0)
            time.sleep(0.05)
            return iter([{
                "choices": [{
                    "text": "```patch:app.js\n<<<<<<< SEARCH\nfunction missing() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                    "finish_reason": "stop",
                }]
            }])

        try:
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            proj = self._setup_project(sid)
            mock_llm = _RepairLifecycleMockLLM([_hold_after_pass1])
            rt.llm = mock_llm
            rt.status = "ready"

            t0 = time.monotonic()
            events = self._run_chat(sid, proj["id"], client_req_id="req-rep-busy")
            elapsed = time.monotonic() - t0
            release_lock.set()

            self.assertTrue(lock_held.is_set(), "Boshqa so'rov lock ni olgan bo'lishi kerak edi")
            self.assertLess(elapsed, 3.8, f"Repair lock kutishi 2.5s chegarasidan oshib ketdi: {elapsed:.2f}s")
            self.assertGreaterEqual(elapsed, 2.2, f"Repair bounded kutishi kutilganidek ishlamadi: {elapsed:.2f}s")
            self.assertEqual(mock_llm.call_count, 1, "Lock band bo'lganda repair LLM ni chaqirmasligi kerak")
            self.assertFalse(
                rt.is_cancelled(other_sid, other_req_id, other_epoch),
                "Repair boshqa yangi so'rovni preempt qilmasligi shart!",
            )
            self.assertTrue(any(ev.get("type") == "done" for ev in events))
        finally:
            release_lock.set()
            time.sleep(0.05)
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            if proj:
                sql_engine.delete_project(proj["id"])
            app_mod.delete_chat_session_completely(sid)

    def test_stop_and_preemption_during_repair_abort_cleanly_without_saving(self):
        sid = "phase1-repair-cancel"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj = None

        def _repair_stream_cancelled(kwargs):
            crit = kwargs.get("stopping_criteria")
            self.assertIsNotNone(crit)
            # Stop signalini repair davomida yuboramiz
            rt.cancel_current(client_request_id="req-rep-cancel")
            self.assertTrue(rt.is_lock_holder_cancelled())
            self.assertTrue(crit[0](None, None))
            yield {
                "choices": [{
                    "text": "```patch:app.js\n<<<<<<< SEARCH\n  document.getElementById('ttl').textContent = 'Old';\n=======\n  document.getElementById('ttl').textContent = 'MUST_NOT_SAVE';\n>>>>>>> REPLACE\n```",
                    "finish_reason": None,
                }]
            }

        try:
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            proj = self._setup_project(sid)
            mock_llm = _RepairLifecycleMockLLM([
                "```patch:app.js\n<<<<<<< SEARCH\nfunction missing() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                _repair_stream_cancelled,
            ])
            rt.llm = mock_llm
            rt.status = "ready"

            events = self._run_chat(sid, proj["id"], client_req_id="req-rep-cancel")
            self.assertEqual(mock_llm.call_count, 2)
            self.assertIsNone(rt._holder_sid)
            self.assertFalse(rt.inference_lock.locked())
            self.assertGreaterEqual(mock_llm.reset_calls, 1)

            saved = sql_engine.get_project_by_id(proj["id"])
            self.assertIn("'Old'", saved["files"]["app.js"])
            self.assertNotIn("MUST_NOT_SAVE", saved["files"]["app.js"])
            done_evs = [ev for ev in events if ev.get("type") == "done"]
            self.assertTrue(done_evs and done_evs[-1].get("finish_reason") == "cancelled")
        finally:
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            if proj:
                sql_engine.delete_project(proj["id"])
            app_mod.delete_chat_session_completely(sid)

    def test_new_request_preempts_repair_and_exception_releases_lock(self):
        sid = "phase1-repair-preempt-exc"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj = None

        def _repair_raises_on_preempt(kwargs):
            # Boshqa sessiyadan yangi so'rov kelib repair ni preempt qiladi
            new_req_id, _ = rt.start_session_request("phase1-incoming-new-sid", client_request_id="incoming-1")
            rt.preempt_other_sessions("phase1-incoming-new-sid", new_req_id)
            self.assertTrue(rt.is_lock_holder_cancelled())
            raise app_mod._LlamaEvalCancelled("Preempted during repair prefill")

        def _repair_raises_runtime_err(kwargs):
            raise RuntimeError("Simulated repair failure")

        try:
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            proj = self._setup_project(sid)

            # A) Preemption (_LlamaEvalCancelled)
            mock_preempt = _RepairLifecycleMockLLM([
                "```patch:app.js\n<<<<<<< SEARCH\nfunction missing() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                _repair_raises_on_preempt,
            ])
            rt.llm = mock_preempt
            rt.status = "ready"
            events_a = self._run_chat(sid, proj["id"], client_req_id="req-rep-preempt")
            self.assertEqual(mock_preempt.call_count, 2)
            self.assertIsNone(rt._holder_sid)
            self.assertFalse(rt.inference_lock.locked())
            self.assertTrue(any(ev.get("type") == "done" for ev in events_a))

            # B) Exception during repair
            mock_err = _RepairLifecycleMockLLM([
                "```patch:app.js\n<<<<<<< SEARCH\nfunction missing() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                _repair_raises_runtime_err,
            ])
            rt.llm = mock_err
            events_b = self._run_chat(sid, proj["id"], client_req_id="req-rep-err")
            self.assertEqual(mock_err.call_count, 2)
            self.assertIsNone(rt._holder_sid)
            self.assertFalse(rt.inference_lock.locked())
            self.assertTrue(any(ev.get("type") == "done" for ev in events_b))
        finally:
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            if proj:
                sql_engine.delete_project(proj["id"])
            app_mod.delete_chat_session_completely(sid)

    def test_e2e_finish_reason_length_blocks_existing_file_overwrite(self):
        sid = "phase1-length-protect"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj = None

        def _truncated_stream(kwargs):
            return iter([{
                "choices": [{
                    "text": '<file path="app.js">\nfunction updateTitle() {\n  // kesilgan kod\n</file>',
                    "finish_reason": "length",
                }]
            }])

        try:
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            proj = self._setup_project(sid)
            orig_app_js = proj["files"]["app.js"]
            mock_llm = _RepairLifecycleMockLLM([_truncated_stream])
            rt.llm = mock_llm
            rt.status = "ready"

            events = self._run_chat(sid, proj["id"], client_req_id="req-length-guard")
            saved = sql_engine.get_project_by_id(proj["id"])
            self.assertEqual(saved["files"]["app.js"], orig_app_js)
            self.assertTrue(any(ev.get("type") == "done" for ev in events))
        finally:
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            if proj:
                sql_engine.delete_project(proj["id"])
            app_mod.delete_chat_session_completely(sid)

    def test_post_save_repair_snapshots_unsaved_editor_state_and_aborts_on_snapshot_failure(self):
        """
        1) Post-Save Repair saqlashidan oldin req.workspace_files != DB bo'lsa,
           foydalanuvchining saqlanmagan editor holati snapshot qilinadi va ichida saqlanmagan kod saqlanadi.
        2) Bir xil holat uchun takroriy snapshot yaratilmaydi.
        3) Snapshot xato bersa, saqlash bekor qilinadi (fail-closed) va DB o'zgarmaydi.
        """
        sid = "phase1-repair-unsaved-snap"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj = None
        try:
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            proj = self._setup_project(sid)
            orig_db_app = proj["files"]["app.js"]

            unsaved_app = (
                "// USER_UNSAVED_EDITOR_CODE_V99\n"
                "function updateTitle() {\n"
                "  document.getElementById('ttl').textContent = 'EditorUnsaved';\n"
                "}\n"
            )
            unsaved_ws = {
                "index.html": proj["files"]["index.html"],
                "app.js": unsaved_app,
            }

            # A) Pass-1 patch mos kelmaydi (saqlamaydi) -> Post-Save Repair muvaffaqiyatli patch qiladi
            mock_llm = _RepairLifecycleMockLLM([
                "```patch:app.js\n<<<<<<< SEARCH\nfunction doesNotExist() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                "```patch:app.js\n<<<<<<< SEARCH\n  document.getElementById('ttl').textContent = 'EditorUnsaved';\n=======\n  document.getElementById('ttl').textContent = 'RepairedAfterUnsaved';\n>>>>>>> REPLACE\n```",
            ])
            rt.llm = mock_llm
            rt.status = "ready"

            events = self._run_chat(
                sid,
                proj["id"],
                client_req_id="req-rep-unsaved-ok",
                workspace_files=unsaved_ws,
            )
            self.assertEqual(mock_llm.call_count, 2)
            saved_after = sql_engine.get_project_by_id(proj["id"])
            self.assertIn("RepairedAfterUnsaved", saved_after["files"]["app.js"])
            self.assertIn("USER_UNSAVED_EDITOR_CODE_V99", saved_after["files"]["app.js"])

            snaps = sql_engine.get_project_snapshots(proj["id"], include_files=True)
            pre_edit_snaps = [s for s in snaps if s.get("label") == "Tahrirdan oldingi ish muhiti"]
            self.assertEqual(len(pre_edit_snaps), 1, f"Aynan 1 ta pre-edit snapshot kutilgan edi, topildi: {len(pre_edit_snaps)}")
            self.assertIn("USER_UNSAVED_EDITOR_CODE_V99", pre_edit_snaps[0]["files"]["app.js"])
            self.assertIn("EditorUnsaved", pre_edit_snaps[0]["files"]["app.js"])

            # Snapshot orqali saqlanmagan editor kodini qaytarib olish ishlashini tasdiqlaymiz
            restored = sql_engine.restore_project_snapshot(proj["id"], pre_edit_snaps[0]["id"])
            self.assertIsNotNone(restored)
            self.assertIn("EditorUnsaved", restored["files"]["app.js"])
            self.assertTrue(any(ev.get("type") == "done" for ev in events))

            # B) Snapshot xato bersa -> Post-Save Repair DB ustiga yozmasdan fail-closed bekor qiladi
            sql_engine.save_project(
                title=proj["title"],
                category=proj.get("category", "web_app"),
                proj_id=proj["id"],
                files={"index.html": proj["files"]["index.html"], "app.js": orig_db_app},
                session_id=sid,
                skip_verify=True,
            )
            mock_llm_fail = _RepairLifecycleMockLLM([
                "```patch:app.js\n<<<<<<< SEARCH\nfunction doesNotExist() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                "```patch:app.js\n<<<<<<< SEARCH\n  document.getElementById('ttl').textContent = 'EditorUnsaved';\n=======\n  document.getElementById('ttl').textContent = 'MUST_NOT_OVERWRITE_ON_SNAP_FAIL';\n>>>>>>> REPLACE\n```",
            ])
            rt.llm = mock_llm_fail
            with patch.object(app_mod, "create_manual_snapshot", side_effect=RuntimeError("Simulated snapshot IO error")):
                events_fail = self._run_chat(
                    sid,
                    proj["id"],
                    client_req_id="req-rep-unsaved-fail",
                    workspace_files=unsaved_ws,
                )

            saved_protected = sql_engine.get_project_by_id(proj["id"])
            self.assertEqual(saved_protected["files"]["app.js"], orig_db_app)
            self.assertNotIn("MUST_NOT_OVERWRITE_ON_SNAP_FAIL", saved_protected["files"]["app.js"])
            self.assertTrue(
                any(ev.get("type") == "agent_step" and ev.get("status") == "error" for ev in events_fail),
                "Snapshot xatosi bo'lganda foydalanuvchiga error agent_step yuborilishi kerak",
            )
        finally:
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            if proj:
                sql_engine.delete_project(proj["id"])
            app_mod.delete_chat_session_completely(sid)

    def test_repair_generic_exception_resets_kv_cache_and_handles_reset_failure(self):
        """
        Post-Save Repair inference boshlangandan keyin umumiy Exception yuz bersa:
        1) llm.reset() chaqiriladi, cache_dirty/pending_kv_reset tozalanadi, lock_holder va lock ozod qilinadi.
        2) Qisman chiqgan chunklar saqlanmaydi va boshqa sessiya holati buzilmaydi.
        3) Agar llm.reset() ning o'zi ham xato bersa, cache_dirty=True va pending_kv_reset=True qoladi.
        """
        sid = "phase1-repair-exc-kv"
        other_sid = "phase1-other-innocent-sid"
        rt = app_mod.runtime
        prev_llm = rt.llm
        prev_rag = app_mod.retrieve_hybrid_knowledge
        proj = None

        def _repair_stream_crashes_midway(kwargs):
            yield {
                "choices": [{
                    "text": "```patch:app.js\n<<<<<<< SEARCH\n  document.getElementById('ttl').textContent = 'Old';\n=======\n  document.getElementById('ttl').textContent = 'CRASH_PARTIAL';\n>>>>>>> REPLACE\n```",
                    "finish_reason": None,
                }]
            }
            raise RuntimeError("Simulated mid-stream llama exception")

        try:
            app_mod.retrieve_hybrid_knowledge = lambda *a, **kw: []
            proj = self._setup_project(sid)
            orig_app = proj["files"]["app.js"]

            # Boshqa sessiya holati buzilmasligini tekshirish uchun ro'yxatdan o'tkazamiz
            other_req_id, other_epoch = rt.start_session_request(other_sid, client_request_id="other-active-1")

            # A) Umumiy Exception -> llm.reset() muvaffaqiyatli chaqiriladi
            mock_crash = _RepairLifecycleMockLLM([
                "```patch:app.js\n<<<<<<< SEARCH\nfunction missing() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                _repair_stream_crashes_midway,
            ])
            rt.llm = mock_crash
            rt.status = "ready"
            rt.cache_dirty = False
            rt.pending_kv_reset = False

            events_a = self._run_chat(sid, proj["id"], client_req_id="req-rep-exc-a")
            self.assertEqual(mock_crash.call_count, 2)
            self.assertGreaterEqual(mock_crash.reset_calls, 1, "Generic Exception dan keyin llm.reset() chaqirilishi shart!")
            self.assertFalse(rt.cache_dirty)
            self.assertFalse(rt.pending_kv_reset)
            self.assertIsNone(rt._holder_sid)
            self.assertFalse(rt.inference_lock.locked())
            self.assertFalse(rt.is_cancelled(other_sid, other_req_id, other_epoch))
            saved_a = sql_engine.get_project_by_id(proj["id"])
            self.assertEqual(saved_a["files"]["app.js"], orig_app)
            self.assertNotIn("CRASH_PARTIAL", saved_a["files"]["app.js"])
            self.assertTrue(any(ev.get("type") == "done" for ev in events_a))

            # B) Umumiy Exception + llm.reset() ham xato bersa -> cache_dirty=True va pending_kv_reset=True qoladi
            class _ResetFailingMockLLM(_RepairLifecycleMockLLM):
                def reset(self):
                    self.reset_calls += 1
                    raise RuntimeError("KV reset hardware error")

            mock_reset_fail = _ResetFailingMockLLM([
                "```patch:app.js\n<<<<<<< SEARCH\nfunction missing() {}\n=======\nfunction x() {}\n>>>>>>> REPLACE\n```",
                _repair_stream_crashes_midway,
            ])
            rt.llm = mock_reset_fail
            rt.cache_dirty = False
            rt.pending_kv_reset = False

            events_b = self._run_chat(sid, proj["id"], client_req_id="req-rep-exc-b")
            self.assertEqual(mock_reset_fail.call_count, 2)
            self.assertGreaterEqual(mock_reset_fail.reset_calls, 1)
            self.assertTrue(rt.cache_dirty, "llm.reset() xato berganda cache_dirty=True qolishi shart!")
            self.assertTrue(rt.pending_kv_reset, "llm.reset() xato berganda pending_kv_reset=True qolishi shart!")
            self.assertIsNone(rt._holder_sid)
            self.assertFalse(rt.inference_lock.locked())
            self.assertTrue(any(ev.get("type") == "done" for ev in events_b))
        finally:
            rt.cache_dirty = False
            rt.pending_kv_reset = False
            rt.llm = prev_llm
            app_mod.retrieve_hybrid_knowledge = prev_rag
            if proj:
                sql_engine.delete_project(proj["id"])
            app_mod.delete_chat_session_completely(sid)
            app_mod.delete_chat_session_completely(other_sid)


if __name__ == "__main__":
    unittest.main()
