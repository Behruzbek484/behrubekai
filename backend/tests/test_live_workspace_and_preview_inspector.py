import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as backend_app


class TestLiveWorkspaceAndPreviewInspector(unittest.TestCase):
    def test_infer_live_fence_filename(self):
        self.assertEqual(backend_app._infer_live_fence_filename("html"), "index.html")
        self.assertEqual(backend_app._infer_live_fence_filename("css"), "style.css")
        self.assertEqual(backend_app._infer_live_fence_filename("javascript"), "app.js")
        self.assertEqual(backend_app._infer_live_fence_filename("html:index.html"), "index.html")
        self.assertEqual(backend_app._infer_live_fence_filename("js:utils/calc.js"), "utils/calc.js")
        self.assertEqual(backend_app._infer_live_fence_filename("python:main.py"), "main.py")
        self.assertIsNone(backend_app._infer_live_fence_filename("sandbox"))
        self.assertIsNone(backend_app._infer_live_fence_filename("patch"))

    def test_file_tag_streams_immediately_before_closing_tag(self):
        tracker = backend_app._LiveWorkspaceStreamTracker(
            enabled=True,
            track_fences=True,
            min_emit_interval_sec=0.05,
        )
        evs1 = tracker.feed('<file path="index.html">\n<h1>Salom', now_ts=1.0)
        live1 = [e for e in evs1 if e.get("type") == "live_file_update"]
        self.assertEqual(len(live1), 1, "Birinchi belgilardanoq live_file_update chiqishi kerak")
        self.assertEqual(live1[0]["path"], "index.html")
        self.assertEqual(live1[0]["done"], False)
        self.assertIn("<h1>Salom", live1[0]["content"])

        evs2 = tracker.feed(" Dunyo</h1>", now_ts=1.06)
        live2 = [e for e in evs2 if e.get("type") == "live_file_update"]
        self.assertEqual(len(live2), 1)
        self.assertIn("<h1>Salom Dunyo</h1>", live2[0]["content"])
        self.assertEqual(live2[0]["done"], False)

        evs3 = tracker.feed("\n</file>", now_ts=1.08)
        live3 = [e for e in evs3 if e.get("type") == "live_file_update"]
        self.assertEqual(len(live3), 1)
        self.assertEqual(live3[0]["done"], True)
        self.assertEqual(live3[0]["content"], "<h1>Salom Dunyo</h1>")

    def test_markdown_fence_streams_live_only_when_workspace_fence_tracking_enabled(self):
        ws_tracker = backend_app._LiveWorkspaceStreamTracker(
            enabled=True,
            track_fences=True,
            min_emit_interval_sec=0.05,
        )
        evs_a = ws_tracker.feed("Mana loyiha:\n```html\n<main>Test", now_ts=2.0)
        live_a = [e for e in evs_a if e.get("type") == "live_file_update"]
        self.assertEqual(len(live_a), 1)
        self.assertEqual(live_a[0]["path"], "index.html")
        self.assertIn("<main>Test", live_a[0]["content"])

        evs_b = ws_tracker.feed(" OK</main>\n```", now_ts=2.1)
        live_b = [e for e in evs_b if e.get("type") == "live_file_update"]
        self.assertEqual(len(live_b), 1)
        self.assertEqual(live_b[0]["done"], True)
        self.assertEqual(live_b[0]["content"], "<main>Test OK</main>")

        # Chat rejimida track_fences=False bo'lganda oddiy Markdown kod bloklari ish muhitiga tushmasligi kerak
        chat_tracker = backend_app._LiveWorkspaceStreamTracker(
            enabled=True,
            track_fences=False,
            min_emit_interval_sec=0.05,
        )
        chat_evs = chat_tracker.feed("```python\nprint(42)\n```", now_ts=3.0)
        self.assertEqual([e for e in chat_evs if e.get("type") == "live_file_update"], [])

    def test_flush_salvages_partial_streamed_file(self):
        tracker = backend_app._LiveWorkspaceStreamTracker(
            enabled=True,
            track_fences=True,
            min_emit_interval_sec=0.5,
        )
        tracker.feed('<file path="style.css">\nbody { color: #111; }', now_ts=1.0)
        tracker.feed("\nmain { padding: 16px; }", now_ts=1.1)
        flushed = tracker.flush()
        live_flushed = [e for e in flushed if e.get("type") == "live_file_update"]
        self.assertEqual(len(live_flushed), 1)
        self.assertEqual(live_flushed[0]["path"], "style.css")
        self.assertEqual(live_flushed[0]["done"], True)
        self.assertIn("padding: 16px;", live_flushed[0]["content"])

    def test_chat_request_accepts_preview_dom_report_and_code_target(self):
        req = backend_app.ChatRequest(
            message="Xatoni tuzat",
            workspace_open=True,
            code_target="workspace",
            preview_dom_report="Viewport: 390x844px | - (XATO/overflow): Gorizontal toshish",
        )
        self.assertEqual(req.code_target, "workspace")
        self.assertIn("Gorizontal toshish", req.preview_dom_report or "")

    def test_stream_tag_filter_strips_all_thought_variants(self):
        flt = backend_app._LiveStreamTagFilter(strip_think=True)
        out = flt.feed("<thought>yashirin</thought><|thought|>yana yashirin<|/thought|>Toza javob") + flt.flush()
        self.assertEqual(out.strip(), "Toza javob")

    def test_history_sanitizer_strips_all_thought_tags(self):
        import pipeline_router as pr
        cleaned = pr.sanitize_history_messages_for_model([
            {"role": "user", "content": "Salom"},
            {"role": "assistant", "content": "<thought>ichki fikr</thought>Assalomu alaykum!"},
            {"role": "user", "content": "2+2 nechchi?"},
            {"role": "assistant", "content": "Hisoblayman...</think>\n4 bo'ladi."},
        ])
        self.assertEqual(len(cleaned), 4)
        self.assertEqual(cleaned[1]["content"], "Assalomu alaykum!")
        self.assertEqual(cleaned[3]["content"], "4 bo'ladi.")


if __name__ == "__main__":
    unittest.main()

