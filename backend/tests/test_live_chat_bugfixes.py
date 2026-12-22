"""
Regression tests for live chat bugfixes:
1. Ground-Truth Verification ('0 bayt yozilmadi') must NOT trigger on ordinary general chat
   replies containing Uzbek verbs like 'yozdim', 'tayyorladim', 'qo'shdim', while STILL
   firing on real workspace/project/webapp edit turns.
2. select_active_history_window & should_pin_first_message must preserve Turn 1 when referenced
   by a short single-stem follow-up ('salom ahmoq' -> 'nega ahmoq desam ham etiroz bildirmading')
   and NEVER start the active history window with an orphaned 'assistant' message.
3. Casual 2nd-person conversational remarks must NOT inject MODEL_WEB_SEARCH_TOOL_HINT, while
   factual knowledge queries still enable model-driven web_search.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as app_mod
import pipeline_router as pr
import sql_engine as sql_mod


import asyncio


def _parse_sse_events(body_iter):
    async def _drain():
        chunks = []
        async for chunk in body_iter:
            chunks.append(chunk)
        return chunks

    raw_chunks = asyncio.run(_drain()) if hasattr(body_iter, "__aiter__") else list(body_iter)
    events = []
    for chunk in raw_chunks:
        raw = chunk.decode("utf-8", errors="ignore") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
        for line in raw.splitlines():
            if line.startswith("data: "):
                try:
                    events.append(json.loads(line[6:]))
                except Exception:
                    pass
    return events


class _CapturingMockLlama:
    def __init__(self, reply_text: str):
        self.reply_text = reply_text
        self.prompts = []

    def tokenize(self, b, add_bos=False, special=True):
        return list(range(max(1, len(b) // 3)))

    def create_completion(self, **kwargs):
        self.prompts.append(str(kwargs.get("prompt") or ""))
        text = self.reply_text
        if kwargs.get("stream"):
            def _gen():
                yield {"choices": [{"text": text, "finish_reason": None}]}
                yield {"choices": [{"text": "", "finish_reason": "stop"}]}
            return _gen()
        return {"choices": [{"text": text, "finish_reason": "stop"}]}

    def reset(self):
        pass


class TestLiveChatBugfixes(unittest.TestCase):
    def test_select_active_history_window_never_starts_with_orphan_assistant(self):
        # 4 messages with unrelated Turn 1 -> Turn 1 excluded, orphaned A1 must ALSO be dropped
        hist_4 = [
            {"role": "user", "content": "Tuman hokimligiga asfalt haqida murojaatnoma yozib ber"},
            {"role": "assistant", "content": "Mana hokimlikka murojaatnoma matni."},
            {"role": "user", "content": "Rahmat, tushunarli."},
            {"role": "assistant", "content": "Arzimaydi!"},
        ]
        win_4 = pr.select_active_history_window(
            hist_4,
            tail_count=3,
            include_first=True,
            current_query="Sulton Mehmed II Fotih kim?",
            is_project_linked=False,
        )
        self.assertGreaterEqual(len(win_4), 2)
        self.assertEqual(win_4[0]["role"], "user", f"History must start with user, got: {win_4}")
        self.assertNotIn("murojaatnoma", win_4[0]["content"].lower())

        # 6 messages with unrelated Turn 1 -> prepends paired U2 (NOT U1) so 2 full pairs remain
        hist_6 = [
            {"role": "user", "content": "HOKIMLIK_ANCHOR: Murojaatnoma yoz"},
            {"role": "assistant", "content": "Mana murojaatnoma."},
            {"role": "user", "content": "Python list comprehension nima?"},
            {"role": "assistant", "content": "Qisqa ro'yxat sintaksisi."},
            {"role": "user", "content": "Rahmat."},
            {"role": "assistant", "content": "Arzimaydi!"},
        ]
        win_6 = pr.select_active_history_window(
            hist_6,
            tail_count=3,
            include_first=True,
            current_query="Sulton Mehmed II Fotih kim?",
            is_project_linked=False,
        )
        self.assertEqual(win_6[0]["role"], "user")
        self.assertIn("Python list comprehension", win_6[0]["content"])
        self.assertFalse(any("HOKIMLIK_ANCHOR" in m["content"] for m in win_6))

    def test_short_turn1_pinning_and_conversational_direct_detection(self):
        self.assertTrue(
            pr.should_pin_first_message(
                "salom ahmoq",
                "nega ahmoq desam ham etiroz bildirmading",
                is_project_linked=False,
            )
        )
        is_conv, reason = pr.is_conversational_or_direct_llm_query(
            "nega ahmoq desam ham etiroz bildirmading"
        )
        self.assertTrue(is_conv, f"Expected conversational direct query, got reason={reason}")

        # Factual / external lookup queries must remain unaffected
        is_conv_fact, _ = pr.is_conversational_or_direct_llm_query(
            "1402-yilgi Anqara jangida Amir Temur g'alaba qozonganmi?"
        )
        self.assertFalse(is_conv_fact)
        is_conv_lookup, _ = pr.is_conversational_or_direct_llm_query(
            "senga aytdim, kun.uz yangiliklarini qidirib ko'r"
        )
        self.assertFalse(is_conv_lookup)

    def test_e2e_casual_3turn_chat_keeps_turn1_no_web_hint_and_no_false_gt_warning(self):
        rt = app_mod.runtime
        prev_llm = rt.llm
        sid = "chat-regression-salom-ahmoq-test"
        try:
            app_mod.delete_chat_session_completely(sid)
            sql_mod.save_chat_message(sid, "user", "salom ahmoq")
            sql_mod.save_chat_message(sid, "assistant", "Salom! Sizga qanday yordam bera olaman?")
            sql_mod.save_chat_message(sid, "user", "senga bundan oldingi xabarda nima dedim")
            sql_mod.save_chat_message(
                sid,
                "assistant",
                'Sizning oldingi xabaringiz: "salom ahmoq".\n\nMen sizga qanday yordam bera olaman?',
            )

            # Reply deliberately contains everyday Uzbek verbs ('yozdim', 'tayyorladim') that previously
            # triggered Ground-Truth Verification ('0 bayt yozilmadi') on ordinary chat!
            mock_llm = _CapturingMockLlama(
                'Men sizning birinchi xabaringizdagi "salom ahmoq" so\'zini ko\'rdim va bosiqlik bilan javob yozdim.'
            )
            rt.llm = mock_llm

            resp = app_mod.chat_stream_completion(
                app_mod.ChatRequest(
                    message="nega ahmoq desam ham etiroz bildirmading",
                    session_id=sid,
                    mode="standard",
                    think_mode="off",
                    client_request_id="reg-salom-ahmoq-3",
                ),
                SimpleNamespace(headers={}),
            )
            events = _parse_sse_events(resp.body_iterator)
            final_text = "".join(e.get("text", "") for e in events if e.get("type") == "token")
            err_steps = [
                e
                for e in events
                if e.get("type") == "agent_step"
                and (e.get("status") == "error" or e.get("ui_status") == "Error")
            ]

            self.assertEqual(len(mock_llm.prompts), 1)
            sent_prompt = mock_llm.prompts[0]
            # 1) Turn 1 user message MUST be present, and history MUST NOT start with orphaned assistant!
            self.assertIn("<|im_start|>user\nsalom ahmoq<|im_end|>", sent_prompt)
            sys_end = sent_prompt.find("<|im_end|>\n")
            after_sys = sent_prompt[sys_end + len("<|im_end|>\n") :]
            self.assertTrue(
                after_sys.startswith("<|im_start|>user\n"),
                f"First message after system must be user, got: {after_sys[:120]!r}",
            )
            # 2) Pure conversational chat MUST NOT inject web_search tool hint
            self.assertNotIn("Jonli qidiruv vositasi", sent_prompt)
            self.assertNotIn('"name": "web_search"', sent_prompt)
            # 3) Ordinary chat reply with 'yozdim' MUST NOT trigger workspace 0-byte warning
            self.assertNotIn("ish muhitiga hech qanday fayl yozilmadi", final_text.lower())
            self.assertEqual(err_steps, [], f"Unexpected error agent_steps in general chat: {err_steps}")
        finally:
            rt.llm = prev_llm
            app_mod.delete_chat_session_completely(sid)


if __name__ == "__main__":
    unittest.main()
