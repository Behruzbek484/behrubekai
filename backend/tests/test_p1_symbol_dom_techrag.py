"""
P1 Kodlash Tizimi Kuchaytirish Testlari:
1. Symbol-First Workspace Context (`extract_symbol_line_spans`, `format_symbol_first_preview`,
   `build_selective_workspace_context`, `_detect_seen_files_in_messages`)
2. Real Headless Node.js DOM Runtime Verifier (`verify_web_project_dom_runtime`,
   `diagnose_project_files`, `validate_workspace_auto_check`)
3. Kengaytirilgan Tech RAG FTS5 bilim bazasi (`TECH_RAG_SEED_DOCS`, `search_tech_rag`,
   `classify_rag_domain` izolyatsiyasi va <5ms tezlik)
"""

import os
import shutil
import sys
import time
import unittest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import code_verifier as cv
import offline_rag_db as odb
import pipeline_router as pr
import react_agent as ra
import sql_engine as se
import workspace_context as wc
from seed_tech_rag import TECH_RAG_SEED_DOCS


class TestP1SymbolFirstWorkspaceContext(unittest.TestCase):
    def test_extract_symbol_line_spans_multi_language(self):
        js_code = "\n".join([
            "// header",
            "export function initApp(root) {",
            "  return root;",
            "}",
            "const calculateTax = (amount) => {",
            "  return amount * 0.12;",
            "};",
            "class InvoiceManager {",
            "  save() {}",
            "}",
        ])
        spans = wc.extract_symbol_line_spans("billing.js", js_code)
        joined = " | ".join(spans)
        self.assertIn("L2-4:initApp", joined)
        self.assertIn("L5-7:calculateTax", joined)
        self.assertIn("L8-10:InvoiceManager", joined)

        py_code = "\n".join([
            "def first_fn():",
            "    return 1",
            "",
            "class DataStore:",
            "    def get(self):",
            "        return None",
        ])
        py_spans = wc.extract_symbol_line_spans("store.py", py_code)
        self.assertTrue(any(s.startswith("L1-2:first_fn") for s in py_spans), py_spans)
        self.assertTrue(any(":DataStore" in s for s in py_spans), py_spans)

        html_code = '<div id="mainShell">\n  <canvas id="gameCanvas"></canvas>\n</div>\n'
        html_spans = wc.extract_symbol_line_spans("index.html", html_code)
        self.assertIn("L1:#mainShell", html_spans)
        self.assertIn("L2:#gameCanvas", html_spans)

    def test_symbol_first_preview_surfaces_middle_target_and_react_truncated_detection(self):
        # 160 qatorli katta JS fayl: o'rtada `calculateInvoiceTax` funksiyasi bor
        top_lines = [f"const fillerTop{i} = {i}; // yordamchi qiymat {i}" for i in range(1, 55)]
        mid_lines = [
            "function calculateInvoiceTax(subtotal, rate) {",
            "  const cleanSub = Math.max(0, Number(subtotal) || 0);",
            "  const cleanRate = Math.max(0, Number(rate) || 0);",
            "  return Math.round(cleanSub * cleanRate * 100) / 100;",
            "}",
        ]
        bot_lines = [f"const fillerBot{i} = {i}; // pastki qator {i}" for i in range(1, 100)]
        big_js = "\n".join(top_lines + mid_lines + bot_lines)

        preview = wc.format_symbol_first_preview(
            "app.js",
            "js",
            big_js,
            limit=1200,
            query_low="iltimos loyihadagi hisob-kitob modulidan calculateInvoiceTax funksiyasini tuzatib ber",
        )
        self.assertIn("app.js (qisqartirilgan — jami", preview)
        self.assertIn("Symbol-First kesim", preview)
        self.assertIn("[Simvollar xaritasi:", preview)
        self.assertIn("calculateInvoiceTax", preview)
        # Aniq qator raqami (55:) ko'rsatilishi kerak
        self.assertIn("55: function calculateInvoiceTax(subtotal, rate)", preview)
        self.assertIn("qatorlar o'tkazib yuborildi", preview)
        self.assertNotIn("read_file", preview)

        # react_agent truncated-file detector ham eski, ham yangi Symbol-First markerlarni tanib,
        # qisqartirilgan faylni to'liq o'qilgan (seen) deb hisoblamasligi shart
        seen = ra._detect_seen_files_in_messages(
            [{"role": "system", "content": preview + "\nstyle.css:\n```css:style.css\nbody{}\n```"}],
            {"app.js": big_js, "style.css": "body{}"},
        )
        self.assertNotIn("app.js", seen, "Symbol-First truncated fayl to'liq seen deb belgilanmasligi kerak")
        self.assertIn("style.css", seen)

        # Selective workspace context integration
        ctx = wc.build_selective_workspace_context(
            {
                "title": "Invoice App",
                "files": {
                    "index.html": '<!doctype html><html><body><div id="root"></div><script src="app.js"></script></body></html>',
                    "style.css": "body { margin: 0; }",
                    "app.js": big_js,
                },
            },
            query_low="calculateInvoiceTax funksiyasini tekshir",
            active_file="app.js",
        )
        self.assertIn("calculateInvoiceTax", ctx)
        self.assertIn("80+ qator: SEARCH/REPLACE yoki replace_lines", ctx)


class TestP1NodeDomRuntimeVerifier(unittest.TestCase):
    def setUp(self):
        if not shutil.which("node"):
            self.skipTest("Node.js topilmadi")

    def test_catches_reference_error_and_null_dom_crash_with_line(self):
        broken_ref = {
            "index.html": '<!doctype html><html><body><button id="startBtn">Start</button><script src="app.js"></script></body></html>',
            "app.js": "\n".join([
                "document.addEventListener('DOMContentLoaded', () => {",
                "  const btn = document.getElementById('startBtn');",
                "  btn.textContent = 'Ready';",
                "  nonExistentInitBoard();",
                "});",
            ]),
        }
        rt_res = cv.verify_web_project_dom_runtime(broken_ref)
        self.assertFalse(rt_res["ok"])
        self.assertFalse(rt_res["skipped"])
        self.assertTrue(any(
            e["file"] == "app.js" and int(e["line"]) == 4 and "ReferenceError" in e["message"]
            for e in rt_res["errors"]
        ), rt_res)

        diags = cv.diagnose_project_files(broken_ref)
        self.assertTrue(any(
            d["source"] == "DOM Runtime" and d["severity"] == "error" and d["file"] == "app.js" and d["line"] == 4
            for d in diags
        ), diags)

        auto_chk = wc.validate_workspace_auto_check(broken_ref)
        self.assertFalse(auto_chk["ok"])
        self.assertTrue(any(e["source"] == "DOM Runtime" for e in auto_chk["errors"]), auto_chk)

        # HTML id mavjud bo'lmagan tugunga querySelector(...).addEventListener TypeError'ini ham ushlashi kerak
        broken_null = {
            "index.html": '<!doctype html><html><body><div id="root"></div><script src="app.js"></script></body></html>',
            "app.js": "\n".join([
                "const el = document.querySelector('#missingCard');",
                "el.classList.add('active');",
            ]),
        }
        null_rt = cv.verify_web_project_dom_runtime(broken_null)
        self.assertFalse(null_rt["ok"])
        self.assertTrue(any(
            e["file"] == "app.js" and int(e["line"]) == 2 and "TypeError" in e["message"]
            for e in null_rt["errors"]
        ), null_rt)

    def test_valid_esm_canvas_and_dom_lifecycle_passes_cleanly(self):
        clean_proj = {
            "index.html": "\n".join([
                "<!doctype html>",
                "<html><body>",
                '  <canvas id="board" width="400" height="300"></canvas>',
                '  <button id="resetBtn">Reset</button>',
                '  <script type="module" src="main.js"></script>',
                "</body></html>",
            ]),
            "mathUtils.js": "\n".join([
                "export function clampScore(v) {",
                "  return Math.max(0, Math.min(999, v));",
                "}",
            ]),
            "main.js": "\n".join([
                "import { clampScore } from './mathUtils.js';",
                "document.addEventListener('DOMContentLoaded', () => {",
                "  const canvas = document.getElementById('board');",
                "  const ctx = canvas.getContext('2d');",
                "  ctx.fillStyle = '#22c55e';",
                "  ctx.fillRect(0, 0, 100, 100);",
                "  localStorage.setItem('score', String(clampScore(42)));",
                "  const btn = document.getElementById('resetBtn');",
                "  btn.addEventListener('click', () => { btn.dataset.clicked = '1'; });",
                "  requestAnimationFrame(() => { ctx.clearRect(0, 0, 100, 100); });",
                "});",
            ]),
        }
        rt_res = cv.verify_web_project_dom_runtime(clean_proj)
        self.assertTrue(rt_res["ok"], rt_res)
        self.assertFalse(rt_res["skipped"])
        self.assertEqual(rt_res["errors"], [])

        auto_chk = wc.validate_workspace_auto_check(clean_proj)
        self.assertTrue(auto_chk["ok"], auto_chk)

    def test_skips_external_cdn_or_ts_bundler_projects(self):
        cdn_proj = {
            "index.html": '<!doctype html><html><head><script src="https://cdn.jsdelivr.net/npm/chart.js"></script></head><body><canvas id="c"></canvas><script src="app.js"></script></body></html>',
            "app.js": "new Chart(document.getElementById('c'), {});",
        }
        cdn_res = cv.verify_web_project_dom_runtime(cdn_proj)
        self.assertTrue(cdn_res["ok"])
        self.assertTrue(cdn_res["skipped"])

        ts_proj = {
            "index.html": '<!doctype html><html><body><div id="root"></div><script type="module" src="main.tsx"></script></body></html>',
            "main.tsx": "export const App = () => <div>Hi</div>;",
        }
        ts_res = cv.verify_web_project_dom_runtime(ts_proj)
        self.assertTrue(ts_res["ok"])
        self.assertTrue(ts_res["skipped"])


class TestP1ExpandedTechRag(unittest.TestCase):
    def test_expanded_tech_rag_cards_budget_speed_and_routing(self):
        odb.init_offline_rag_db(seed_curated=True)
        stats = se.get_tech_rag_stats()
        self.assertGreaterEqual(stats["total_docs"], 36)
        self.assertGreaterEqual(len(TECH_RAG_SEED_DOCS), 36)
        for cat in ("backend", "frontend", "security", "devops"):
            self.assertGreaterEqual(stats["by_category"].get(cat, 0), 4, stats)

        # Warm FTS5 + yangi kartalarni tekshirish
        _ = se.search_tech_rag("TypeScript unknown type narrowing", categories=("frontend",), top_k=2, max_chars=1400)
        queries = [
            ("TypeScript type narrowing va discriminated union generics", "frontend", "TypeScript"),
            ("React Hooks useEffect stale closure cleanup", "frontend", "React Hooks"),
            ("Canvas 2D devicePixelRatio HiDPI requestAnimationFrame", "frontend", "Canvas 2D"),
            ("SQLite N+1 query EXPLAIN QUERY PLAN composite index", "backend", "EXPLAIN QUERY PLAN"),
            ("Xavfsiz fayl yuklash MIME magic bytes", "security", "Zaif misol"),
            ("Structured logging exponential backoff readiness health probe", "devops", "Structured Logging"),
        ]
        for q, expected_cat, expected_kw in queries:
            lane, target, cats = pr.classify_knowledge_lane(q)
            self.assertEqual(lane, "tech_rag", f"Lane xato: {q!r} -> {lane}")
            self.assertEqual(target, "tech")
            self.assertIn(expected_cat, cats, f"Kategoriya xato: {q!r} -> {cats}")

            t0 = time.perf_counter()
            hits = se.search_tech_rag(q, categories=(expected_cat,), top_k=2, max_chars=1400)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 5.0, f"Sekin FTS5 ({elapsed_ms:.2f}ms) for {q!r}")
            self.assertGreaterEqual(len(hits), 1, f"Topilmadi: {q!r}")
            self.assertLessEqual(sum(len(h["content"]) for h in hits), 1500)
            self.assertTrue(any(expected_kw in h["content"] or expected_kw in h["title"] for h in hits), hits)

        # Yangi kengayishlar oddiy/tarixiy savollarni buzmasligi shart
        self.assertEqual(pr.classify_knowledge_lane("Samarqand shahri tarixi haqida gapir")[0], "general_rag")
        self.assertEqual(pr.classify_knowledge_lane("sen kimsan?")[0], "direct_llm")


if __name__ == "__main__":
    unittest.main()
