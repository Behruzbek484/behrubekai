"""
Murod Studio — Phase 3.1: Conversation Continuity & Project Memory End-to-End Testlari.

Tekshiriladigan real ssenariylar:
- Ssenariy A: 1-xabarda aytilgan texnik muammo + 5 ta boshqa mavzudagi suhbat + keyingi savol ->
  modelga yetib boradigan real promptda eski muammo tiklanadi va to'g'ri ishlatiladi.
- Ssenariy B: Juda uzun suhbat (18+ xabar aktiv oynadan chiqib ketgan) -> ham avtomatik FTS5/gibrid
  eslash (`<chat_memory>`), ham jonli `search_chat_history` vositasi orqali sana va `session_id`
  bilan aniq topiladi.
- Ssenariy C: Studio qayta ishga tushganda (xotira keshlari tozalanganda / yangi sessiyada) ->
  `project_memories` jadvalidan arxitektura, qarorlar, ochiq muammolar, yakunlangan bosqichlar,
  keyingi vazifalar va foydalanuvchi ko'rsatmalari `<project_memory>` sifatida tiklanadi.
- Ssenariy D: Loyiha A ma'lumotlari hech qachon Loyiha B ga sizib chiqmaydi (Zero Cross-Project Leakage).
- Ko'p qadamli ReAct tool siklida oldingi tool natijalari saqlanishi (`preserve_tail_messages`).
- Maxfiy ma'lumotlarni `[REDACTED]` qilish va `search_chat_history` ni `host_repo` ruxsatidan
  qat'iy ajratish.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app as app_mod
import sql_engine
from pipeline_router import CTX_WINDOW_8192, STATIC_LAYER1_SYSTEM_PROMPT, enforce_4096_context_budget
from project_memory import format_project_memory_for_prompt, redact_sensitive_text
from tool_permissions import (
    TOOL_SCOPE_CHAT_MEMORY,
    TOOL_SCOPE_HOST_REPO,
    TOOL_SCOPE_VIRTUAL,
    PermissionManager,
)


class _ScriptedCaptureLLM:
    """
    5 GB GGUF modelini yuklamasdan, real FastAPI + SSE + ReAct siklida modelga uzatilgan
    ANIQ promptlarni qayd qiluvchi va qadam-baqadam javob qaytaruvchi yengil mock LLM.
    """

    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.captured_prompts: List[str] = []
        self._idx = 0

    def tokenize(self, data: bytes, add_bos: bool = False, special: bool = True) -> List[int]:
        text = data.decode("utf-8", errors="ignore")
        return [1] * max(1, len(text) // 4)

    def create_completion(self, prompt: str, **kwargs: Any):
        self.captured_prompts.append(str(prompt))
        text = self.responses[min(self._idx, len(self.responses) - 1)]
        self._idx += 1

        def _gen():
            yield {
                "choices": [
                    {
                        "text": text,
                        "delta": {"content": text},
                        "finish_reason": "stop",
                    }
                ]
            }

        return _gen()

    def reset(self) -> None:
        return None


def _drain_sse_response(resp: Any) -> List[Dict[str, Any]]:
    body_iter = resp.body_iterator

    def _extract_lines(raw_chunk: Any, out_list: List[Dict[str, Any]]) -> None:
        text = raw_chunk.decode("utf-8", errors="ignore") if isinstance(raw_chunk, (bytes, bytearray)) else str(raw_chunk)
        for line in text.splitlines():
            if line.startswith("data: "):
                payload = line[6:].strip()
                if payload:
                    try:
                        out_list.append(json.loads(payload))
                    except Exception:
                        pass

    events: List[Dict[str, Any]] = []
    if inspect.isasyncgen(body_iter) or hasattr(body_iter, "__aiter__"):
        async def _drain() -> None:
            async for raw in body_iter:
                _extract_lines(raw, events)
        asyncio.run(_drain())
    else:
        for raw in body_iter:
            _extract_lines(raw, events)
    return events


class Phase31ContinuityAndProjectMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db_path = sql_engine.DB_PATH
        sql_engine.DB_PATH = os.path.join(self._tmpdir.name, "test_phase3_1.db")
        sql_engine.init_db()
        self._orig_llm = app_mod.runtime.llm
        self._orig_status = app_mod.runtime.status
        app_mod.runtime.status = "ready"

    def tearDown(self) -> None:
        app_mod.runtime.llm = self._orig_llm
        app_mod.runtime.status = self._orig_status
        sql_engine.DB_PATH = self._orig_db_path
        self._tmpdir.cleanup()

    def _stream_chat(self, payload: Dict[str, Any]) -> tuple[List[Dict[str, Any]], str]:
        req = app_mod.ChatRequest(**payload)

        class _DummyRawRequest:
            headers: Dict[str, str] = {}

            async def is_disconnected(self) -> bool:
                return False

        resp = app_mod.chat_stream_completion(req, _DummyRawRequest())
        events = _drain_sse_response(resp)
        full_text = "".join(str(e.get("text") or "") for e in events if e.get("type") == "token")
        return events, full_text

    # ------------------------------------------------------------------
    # SSENARIY A: 1-xabarda texnik muammo -> 5 ta aloqasiz suhbat -> qayta so'rash
    # ------------------------------------------------------------------
    def test_scenario_a_early_technical_issue_recalled_after_unrelated_turns(self) -> None:
        sid = "chat-scenario-a-001"
        sql_engine.save_chat_message(
            sid,
            "user",
            "Bizning worker-7 xizmatida Redis pool port 6389 da TTL=0 bo'lganda deadlock xatosi chiqyapti.",
        )
        sql_engine.save_chat_message(
            sid,
            "assistant",
            "Tushundim: worker-7 va Redis 6389 deadlock muammosini keyinroq tahlil qilib yechamiz.",
        )

        unrelated_pairs = [
            ("CSS Grid va Flexbox farqi nimada?", "Grid 2D, Flexbox esa 1D joylashuv uchun qulay."),
            ("Qahva damlash uchun suv harorati necha gradus?", "Odatda 92-96 daraja eng maqbul hisoblanadi."),
            ("Toshkentda yozda ob-havo qanday bo'ladi?", "Yoz faslida issiq va quruq bo'ladi."),
            ("UX tugma matni qisqa bo'lishi kerakmi?", "Ha, harakat fe'li bilan 1-3 so'zli matn yaxshi."),
            ("HTML semantic teglariga misol keltir.", "header, main, nav, article va footer teglari."),
        ]
        for u_t, a_t in unrelated_pairs:
            sql_engine.save_chat_message(sid, "user", u_t)
            sql_engine.save_chat_message(sid, "assistant", a_t)

        # Client oxirgi bir nechta xabarni yuboradi (lekin 1-xabar aktiv tail'dan chiqib ketgan!)
        mock_llm = _ScriptedCaptureLLM([
            "Ha, esladim: worker-7 xizmatidagi Redis 6389 portida TTL=0 bo'lgandagi deadlock muammosi uchun connection timeout va max_connections qo'yish kerak."
        ])
        app_mod.runtime.llm = mock_llm

        events, reply_text = self._stream_chat({
            "session_id": sid,
            "message": "Haligi worker-7 Redis deadlock muammosini qanday tuzatamiz?",
            "chat_mode": "standard",
            "history": [
                {"role": "user", "content": "HTML semantic teglariga misol keltir."},
                {"role": "assistant", "content": "header, main, nav, article va footer teglari."},
            ],
        })

        self.assertTrue(any(e.get("type") == "done" for e in events))
        self.assertGreaterEqual(len(mock_llm.captured_prompts), 1)
        delivered_prompt = mock_llm.captured_prompts[0]
        # 1-xabardagi aniq texnik tafsilotlar modelga `<chat_memory>` yoki `<conversation_memory>` orqali yetib borishi shart!
        self.assertIn("6389", delivered_prompt)
        self.assertIn("TTL=0", delivered_prompt)
        self.assertIn("<chat_memory>", delivered_prompt)
        self.assertIn("deadlock", reply_text.lower())

    # ------------------------------------------------------------------
    # SSENARIY B: Juda uzun suhbat (18+ xabar) + jonli `search_chat_history` vositasi
    # ------------------------------------------------------------------
    def test_scenario_b_long_conversation_evicted_and_retrieved_via_search_chat_history_tool(self) -> None:
        sid = "chat-scenario-b-long"
        sql_engine.save_chat_message(
            sid,
            "user",
            "Muhim qaror: barcha JWT tokenlarni Ed25519 bilan imzolaymiz, modul nomi auth_signer_v2.py bo'lsin.",
        )
        sql_engine.save_chat_message(
            sid,
            "assistant",
            "Qabul qilindi: auth_signer_v2.py modulida Ed25519 imzolash sxemasi ishlatiladi.",
        )
        for i in range(1, 10):
            sql_engine.save_chat_message(sid, "user", f"Mavzu #{i}: oddiy dizayn va matn savoli raqam {i}.")
            sql_engine.save_chat_message(sid, "assistant", f"Javob #{i}: oddiy tushuntirish {i}.")

        # Step 1: Qwen `search_chat_history` tool chaqiradi; Step 2: tool natijasiga asoslanib javob yozadi.
        mock_llm = _ScriptedCaptureLLM([
            '<tool_call>{"name": "search_chat_history", "arguments": {"query": "Ed25519 auth_signer_v2", "limit": 5}}</tool_call>',
            "Suhbat tarixidan topildi: biz auth_signer_v2.py modulida Ed25519 algoritmidan foydalanishga qaror qilgan edik.",
        ])
        app_mod.runtime.llm = mock_llm

        events, reply_text = self._stream_chat({
            "session_id": sid,
            "message": "Avvalgi suhbatda qaysi imzolash algoritmi va modul nomini tanlagan edik? Tarixdan qidirib tekshir.",
            "chat_mode": "standard",
            "history": [],
        })

        tool_steps = [e for e in events if e.get("type") == "agent_step" and e.get("tool") == "search_chat_history"]
        done_steps = [s for s in tool_steps if s.get("status") == "done"]
        self.assertGreaterEqual(len(done_steps), 1, f"search_chat_history tool bajarilmadi: {events}")
        self.assertTrue(done_steps[0].get("ok"))
        tool_out = str(done_steps[0].get("output") or "")
        self.assertIn("Ed25519", tool_out)
        self.assertIn("auth_signer_v2.py", tool_out)
        self.assertIn(f"sessiya:{sid}", tool_out)

        # Step 2 promptida ham original savol, ham `<tool_response>` ichidagi natija bo'lishi shart!
        self.assertGreaterEqual(len(mock_llm.captured_prompts), 2)
        step2_prompt = mock_llm.captured_prompts[1]
        self.assertIn("<tool_response", step2_prompt)
        self.assertIn("Ed25519", step2_prompt)
        self.assertIn("auth_signer_v2.py", step2_prompt)
        self.assertIn("Ed25519", reply_text)
        # Host repo ruxsati talab qilinmagan bo'lishi shart!
        self.assertFalse(any(e.get("type") == "permission_required" for e in events))

    # ------------------------------------------------------------------
    # SSENARIY C: Studio qayta ishga tushganda Project Memory tiklanishi
    # ------------------------------------------------------------------
    def test_scenario_c_project_memory_persists_across_restart_and_restores_in_prompt(self) -> None:
        proj = sql_engine.save_project(
            title="Murod CRM",
            category="web_app",
            files={"index.html": "<h1>CRM</h1>", "app.js": "console.log('crm');"},
            session_id="chat-crm-initial",
        )
        pid = int(proj["id"])

        # 1-turn: Loyiha sessiyasida arxitektura, qaror, ochiq muammo va ko'rsatma beriladi
        mock_llm_turn1 = _ScriptedCaptureLLM([
            "Qabul qilindi: 1-bosqich yakunlandi, keyingi vazifa sifatida eksport modulini qo'shamiz."
        ])
        app_mod.runtime.llm = mock_llm_turn1
        self._stream_chat({
            "session_id": f"project_{pid}",
            "project_id": pid,
            "message": (
                "Arxitektura: FastAPI + SQLite FTS5 ishlatamiz. "
                "Texnik qaror: Redis o'rniga lokal SQLite kesh tanladik. "
                "Ochiq muammo: PDF eksportda kirill shrifti xato chiqyapti. "
                "Har doim faqat o'zbek tilida UI yoz, mavjud endpointlarni buzma. "
                "Keyingi vazifa: hisobotlar filtrini qo'shish kerak."
            ),
            "chat_mode": "standard",
        })

        # REST API orqali ham tekshiramiz (`GET /api/projects/{pid}/memory`)
        get_resp = app_mod.api_get_project_memory(pid)
        self.assertTrue(get_resp["ok"])
        mem_data = get_resp["memory"]
        self.assertTrue(any("SQLite" in x or "FastAPI" in x for x in mem_data["architecture"]))
        self.assertTrue(any("SQLite" in x for x in mem_data["decisions"]))
        self.assertTrue(any("PDF" in x or "kirill" in x for x in mem_data["open_issues"]))
        self.assertTrue(any("o'zbek" in x.lower() for x in mem_data["user_instructions"]))
        self.assertTrue(any("hisobot" in x.lower() or "eksport" in x.lower() for x in mem_data["next_tasks"]))

        # Studio restart simulyatsiyasi: in-memory cache'lar tozalanadi, yangi sessiya (`history=[]`) ochiladi
        sql_engine._PROFILE_CACHE.clear()
        mock_llm_after_restart = _ScriptedCaptureLLM([
            "Loyiha xotirasiga ko'ra: FastAPI + SQLite kesh tanlangan, ochiq muammo — PDF kirill shrifti."
        ])
        app_mod.runtime.llm = mock_llm_after_restart

        self._stream_chat({
            "session_id": f"project_{pid}",
            "project_id": pid,
            "message": "Loyihamizning joriy arxitekturasi va ochiq muammolari nimalardan iborat?",
            "chat_mode": "standard",
            "history": [],
        })

        self.assertGreaterEqual(len(mock_llm_after_restart.captured_prompts), 1)
        restarted_prompt = mock_llm_after_restart.captured_prompts[0]
        self.assertIn(f'<project_memory project_id="{pid}"', restarted_prompt)
        self.assertIn("FastAPI", restarted_prompt)
        self.assertIn("PDF", restarted_prompt)
        self.assertIn("o'zbek", restarted_prompt.lower())

        # `PUT /api/projects/{pid}/memory` orqali qo'lda yangilash va saqlanishini tekshirish
        put_resp = app_mod.api_put_project_memory(
            pid,
            app_mod.ProjectMemoryUpdateRequest(
                architecture=["FastAPI + SQLite WAL"],
                completed_steps=["Phase 1 Security yakunlandi"],
                decisions=["Zero external cloud DB"],
                open_issues=[],
                next_tasks=["Phase 4 UI polish"],
                user_instructions=["Har doim backward-compatible bo'lsin"],
            ),
        )
        self.assertTrue(put_resp["ok"])
        self.assertEqual(put_resp["memory"]["completed_steps"], ["Phase 1 Security yakunlandi"])

    # ------------------------------------------------------------------
    # SSENARIY D: Loyiha A ma'lumoti Loyiha B ga HECH QACHON sizib chiqmaydi
    # ------------------------------------------------------------------
    def test_scenario_d_strict_cross_project_isolation(self) -> None:
        proj_a = sql_engine.save_project(
            title="Alpha Billing",
            category="web_app",
            files={"index.html": "<h1>Alpha</h1>"},
            session_id="chat-alpha-origin",
        )
        proj_b = sql_engine.save_project(
            title="Beta Analytics",
            category="web_app",
            files={"index.html": "<h1>Beta</h1>"},
            session_id="chat-beta-origin",
        )
        pid_a, pid_b = int(proj_a["id"]), int(proj_b["id"])

        sql_engine.save_chat_message(
            f"project_{pid_a}",
            "user",
            "Alpha maxfiy arxitektura qarori: PROJECT_ALPHA_STRIPE_LEDGER_991 ishlatamiz.",
        )
        sql_engine.save_project_memory(
            pid_a,
            {
                "decisions": ["PROJECT_ALPHA_STRIPE_LEDGER_991 billing engine"],
                "open_issues": ["ALPHA_ONLY_TAX_BUG_881"],
            },
        )
        sql_engine.save_chat_message(
            f"project_{pid_b}",
            "user",
            "Beta arxitektura qarori: PROJECT_BETA_CLICKHOUSE_772 tahlil bazasi.",
        )
        sql_engine.save_project_memory(
            pid_b,
            {
                "decisions": ["PROJECT_BETA_CLICKHOUSE_772 analytics store"],
            },
        )

        # 1. `search_authorized_chat_history` B loyihadan A ma'lumotini topa olmasligi SHART
        res_b = sql_engine.search_authorized_chat_history(
            f"project_{pid_b}",
            "PROJECT_ALPHA_STRIPE_LEDGER_991",
            project_id=pid_b,
        )
        self.assertEqual(res_b["matches"], [])
        self.assertNotIn(f"project_{pid_a}", res_b["authorized_sessions"])
        self.assertNotIn("chat-alpha-origin", res_b["authorized_sessions"])

        # 2. `search_chat_fts5_memory` B loyihadan A ma'lumotini topa olmasligi SHART
        fts_b = sql_engine.search_chat_fts5_memory(
            f"project_{pid_b}",
            "PROJECT_ALPHA_STRIPE_LEDGER_991",
            allowed_session_ids=res_b["authorized_sessions"],
        )
        self.assertFalse(fts_b["triggered"])
        self.assertNotIn("PROJECT_ALPHA_STRIPE_LEDGER_991", fts_b["chat_memory_block"])

        # 3. Jonli `/api/chat/stream` B loyihada A haqida so'raganda promptda A dan 0 bayt bo'lishi SHART
        mock_llm = _ScriptedCaptureLLM([
            "Beta loyihasi tarixi va xotirasida bunday ma'lumot topilmadi."
        ])
        app_mod.runtime.llm = mock_llm
        self._stream_chat({
            "session_id": f"project_{pid_b}",
            "project_id": pid_b,
            "message": "Avvalgi qarorlarimiz va loyiha xotiramizda nimalar bor?",
            "chat_mode": "standard",
        })
        prompt_b = mock_llm.captured_prompts[0]
        self.assertIn("PROJECT_BETA_CLICKHOUSE_772", prompt_b)
        self.assertNotIn("PROJECT_ALPHA_STRIPE_LEDGER_991", prompt_b)
        self.assertNotIn("ALPHA_ONLY_TAX_BUG_881", prompt_b)

        # 4. Loyiha A o'chirilganda `project_memories` ham atomar o'chishi shart
        sql_engine.delete_project(pid_a)
        mem_a_after = sql_engine.get_project_memory(pid_a)["memory"]
        self.assertEqual(mem_a_after["decisions"], [])

    # ------------------------------------------------------------------
    # KO'P QADAMLI TOOL NATIJALARI SAQLANISHI (BUG #1 REGRESSION GUARD)
    # ------------------------------------------------------------------
    def test_multi_step_tool_results_never_evicted_across_react_steps(self) -> None:
        base_msgs = [
            {"role": "system", "content": STATIC_LAYER1_SYSTEM_PROMPT},
            {"role": "user", "content": "Oldingi burilish 1: kirish"},
            {"role": "assistant", "content": "Oldingi javob 1"},
            {"role": "user", "content": "Oldingi burilish 2: dizayn"},
            {"role": "assistant", "content": "Oldingi javob 2"},
            {"role": "user", "content": "Loyiha fayllarini o'qi va eski qarorlarni tekshir [ORIG_USER_ANCHOR]"},
            {"role": "assistant", "content": '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>'},
            {"role": "user", "content": "<tool_response name=\"list_files\">STEP1_RESULT_INDEX_HTML</tool_response>"},
            {"role": "assistant", "content": '<tool_call>{"name": "read_file", "arguments": {"path": "index.html"}}</tool_call>'},
            {"role": "user", "content": "<tool_response name=\"read_file\">STEP2_RESULT_HEADER_NAV</tool_response>"},
            {"role": "assistant", "content": '<tool_call>{"name": "search_chat_history", "arguments": {"query": "qaror"}}</tool_call>'},
            {"role": "user", "content": "<tool_response name=\"search_chat_history\">STEP3_RESULT_DECISION_OK</tool_response>"},
        ]

        # Hatto preserve_tail_messages=1 (default) bilan ham avtomatik aniqlash BARCHA 3 qadamni saqlashi kerak!
        res = enforce_4096_context_budget(
            base_msgs,
            ctx_size=CTX_WINDOW_8192,
            max_active_history=4,
            current_query="Loyiha fayllarini o'qi va eski qarorlarni tekshir",
        )
        out_msgs = res["messages"]
        self.assertEqual(out_msgs[0]["role"], "system")
        self.assertEqual(out_msgs[0]["content"], STATIC_LAYER1_SYSTEM_PROMPT)
        joined = "\n".join(m["content"] for m in out_msgs)
        self.assertIn("ORIG_USER_ANCHOR", joined)
        self.assertIn("STEP1_RESULT_INDEX_HTML", joined)
        self.assertIn("STEP2_RESULT_HEADER_NAV", joined)
        self.assertIn("STEP3_RESULT_DECISION_OK", joined)
        self.assertLessEqual(res["prompt_tokens"], res["max_prompt_tokens"])

    # ------------------------------------------------------------------
    # SECRET REDACTION & PERMISSION SEPARATION (HOST_REPO != CHAT_MEMORY)
    # ------------------------------------------------------------------
    def test_secret_redaction_and_chat_history_permission_isolation(self) -> None:
        raw_secret_text = (
            "Qaror: Stripe kaliti sk-live-9876543210abcdefghijklmnop, "
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiMSJ9.abc1234567890, "
            "API_KEY=MySuperSecretKey9999, "
            "DB=postgres://admin:TopSecretDbPass99@localhost:5432/prod"
        )
        redacted = redact_sensitive_text(raw_secret_text)
        self.assertNotIn("sk-live-9876543210abcdefghijklmnop", redacted)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", redacted)
        self.assertNotIn("MySuperSecretKey9999", redacted)
        self.assertNotIn("TopSecretDbPass99", redacted)
        self.assertIn("[REDACTED]", redacted)

        # Chat history search ham maxfiy kalitlarni [REDACTED] qilib qaytarishi SHART
        sid = "chat-secret-redaction-001"
        sql_engine.save_chat_message(sid, "user", raw_secret_text)
        sr = sql_engine.search_authorized_chat_history(sid, "Stripe kaliti", top_k=3)
        self.assertGreaterEqual(len(sr["matches"]), 1)
        found_content = sr["matches"][0]["content"]
        self.assertNotIn("sk-live-9876543210abcdefghijklmnop", found_content)
        self.assertNotIn("MySuperSecretKey9999", found_content)
        self.assertNotIn("TopSecretDbPass99", found_content)
        self.assertIn("[REDACTED]", found_content)

        # Project memory ham maxfiy kalitlarni saqlamasligi SHART
        proj = sql_engine.save_project(title="Secret Guard App", category="web_app", files={"index.html": "<p>ok</p>"})
        sql_engine.save_project_memory(int(proj["id"]), {"decisions": [raw_secret_text]})
        pm_prompt = format_project_memory_for_prompt(sql_engine.get_project_memory(int(proj["id"]))["memory"])
        self.assertNotIn("sk-live-9876543210abcdefghijklmnop", pm_prompt)
        self.assertNotIn("TopSecretDbPass99", pm_prompt)

        # Permission separation: `search_chat_history` host_repo ruxsatidan mustaqil!
        pm = PermissionManager()
        eval_hist = pm.evaluate_tool_call(
            session_id="sess-perm-sep",
            scope=TOOL_SCOPE_HOST_REPO,
            tool_name="search_chat_history",
            arguments={"query": "eski qaror", "limit": 3},
        )
        self.assertTrue(eval_hist["allowed"])
        self.assertEqual(eval_hist["decision"], "allow")
        # Ammo host_repo fayl o'qish ruxsati HALI HAM YO'Q!
        self.assertFalse(pm.has_host_repo_read_grant("sess-perm-sep"))
        eval_host_read = pm.evaluate_tool_call(
            session_id="sess-perm-sep",
            scope=TOOL_SCOPE_HOST_REPO,
            tool_name="read_file",
            arguments={"path": "backend/app.py"},
        )
        self.assertFalse(eval_host_read["allowed"])
        self.assertEqual(eval_host_read["decision"], "permission_required")

        # `chat_memory` scope ichida fayl/terminal vositalari qat'iy HARD-DENIED!
        eval_cm_fs = pm.evaluate_tool_call(
            session_id="sess-perm-sep",
            scope=TOOL_SCOPE_CHAT_MEMORY,
            tool_name="read_file",
            arguments={"path": "backend/app.py"},
        )
        self.assertFalse(eval_cm_fs["allowed"])
        self.assertEqual(eval_cm_fs["decision"], "hard_denied")

        # Virtual workspace scope ichida `search_chat_history` ruxsat etiladi
        eval_vw_hist = pm.evaluate_tool_call(
            session_id="sess-perm-sep",
            scope=TOOL_SCOPE_VIRTUAL,
            tool_name="search_chat_history",
            arguments={"query": "loyiha qarori"},
        )
        self.assertTrue(eval_vw_hist["allowed"])

    # ------------------------------------------------------------------
    # REAL SCREENSHOT BUG REGRESSION:
    # "senga bergan chatdagi 3-savolimda qanday savol bergan edim"
    # ------------------------------------------------------------------
    def test_ordinal_chat_history_recall_blocks_web_search_and_returns_exact_turn(self) -> None:
        from chat_memory import extract_ordinal_turn_request, is_memory_recall_query

        # 1) Parser aniqligi + test/imtihon soxta-musbat himoyasi
        exact_user_q = "senga bergan chatdagi 3-savolimda qanday savol bergan edim"
        self.assertTrue(is_memory_recall_query(exact_user_q))
        self.assertEqual(
            extract_ordinal_turn_request(exact_user_q)["index"],
            3,
        )
        self.assertEqual(
            extract_ordinal_turn_request("uchinchi savolimda nima so'ragandim")["index"],
            3,
        )
        self.assertEqual(
            extract_ordinal_turn_request("oxirgi savolim nima edi")["index"],
            -1,
        )
        self.assertEqual(
            extract_ordinal_turn_request("2-javobingda nima deganding")["role"],
            "assistant",
        )
        self.assertEqual(
            extract_ordinal_turn_request("shu chatda qanday savollar berdim")["kind"],
            "list_all",
        )
        # Ko'p punktli imtihon/test savoli recall deb noto'g'ri ushlanmasligi SHART!
        self.assertIsNone(
            extract_ordinal_turn_request("1-savol: Python nima? 2-savol: JavaScript nima?", allow_bare=False)
        )

        # 2) Jonli `/api/chat/stream` oqimida to'liq zanjir tekshiruvi:
        #    5 ta savol (2-sida "2026 transport imtiyozlari", 3-sida aniq noyob savol)
        sid = "chat-ordinal-screenshot-bug-001"
        seeded_questions = [
            "Salom, ishlaring yaxshimi?",
            "2026 yilda transport imtiyozlari qanday bo'ladi?",
            "SQLite FTS5 trigram tokenizer qanday ishlaydi va afzalligi nimada?",
            "FastAPI da SSE stream qanday yoziladi?",
            "React useEffect cleanup nima uchun kerak?",
        ]
        for idx_q, q_txt in enumerate(seeded_questions, start=1):
            sql_engine.save_chat_message(sid, "user", q_txt)
            sql_engine.save_chat_message(sid, "assistant", f"{idx_q}-savolga javob berildi.")

        # Oldingi burilishdan qolgan session search notes'ni ham ataylab qo'shamiz (ifloslantirmasligi shart!)
        try:
            app_mod.record_session_topic_digest(
                sid,
                query="2026 transport imtiyozlari",
                summary="2026 yilda transport imtiyozlari haqida eski qidiruv eslatmasi.",
            )
        except Exception:
            pass

        # Live web search spy — 0 marta chaqirilishi SHART!
        web_calls = []
        orig_live_web = app_mod.live_web_search

        def _spy_live_web(*args, **kwargs):
            web_calls.append((args, kwargs))
            return []

        mock_llm = _ScriptedCaptureLLM([
            "Sizning ushbu chatdagi 3-savolingiz: 'SQLite FTS5 trigram tokenizer qanday ishlaydi va afzalligi nimada?'"
        ])
        app_mod.runtime.llm = mock_llm
        app_mod.live_web_search = _spy_live_web
        try:
            events, reply_text = self._stream_chat({
                "session_id": sid,
                "message": exact_user_q,
                "mode": "standard",
                "think_mode": "on",  # Standard rejimda qolib ketgan think_mode="on" bo'lsa ham 215s think bo'lmasligi kerak!
                "ephemeral_search": True,
                "history": [
                    {"role": "user", "content": seeded_questions[-2]},
                    {"role": "assistant", "content": "4-savolga javob berildi."},
                    {"role": "user", "content": seeded_questions[-1]},
                    {"role": "assistant", "content": "5-savolga javob berildi."},
                ],
            })
        finally:
            app_mod.live_web_search = orig_live_web

        self.assertEqual(len(web_calls), 0, "Suhbat tarixi eslash so'rovida live_web_search HECH QACHON chaqirilmasligi shart!")
        self.assertEqual(len(mock_llm.captured_prompts), 1)
        prompt_sent = mock_llm.captured_prompts[0]
        user_turn_part = prompt_sent.split("<|im_start|>user")[-1]
        self.assertIn("<chat_memory>", user_turn_part)
        self.assertIn("SQLite FTS5 trigram tokenizer qanday ishlaydi", user_turn_part)
        self.assertNotIn("<web_context>", user_turn_part)
        self.assertNotIn("QIDIRUV_NATIJA_YOQ", user_turn_part)
        self.assertNotIn("<session_search_notes>", user_turn_part)
        self.assertNotIn("RAG manbalarini tayanch", user_turn_part)
        # Standard rejimda og'ir `<think>` o'chirilganini tasdiqlaymiz (`QWEN3_NO_THINK_PREFIX` bilan tez javob!)
        self.assertIn("<think>\n\n</think>", prompt_sent)
        self.assertIn("SQLite FTS5 trigram tokenizer", reply_text)

        # 3) `search_authorized_chat_history` vositasi ham tartib raqamli so'rovni aniq topishi SHART
        tool_ord = sql_engine.search_authorized_chat_history(sid, "3-savol")
        self.assertTrue(tool_ord["ok"])
        self.assertEqual(tool_ord["mode"], "ordinal_lookup")
        self.assertEqual(len(tool_ord["matches"]), 1)
        self.assertIn("SQLite FTS5 trigram tokenizer", tool_ord["matches"][0]["content"])
        self.assertEqual(tool_ord["matches"][0]["turn_number"], 3)

        # 4) Chegaradan tashqari so'rov ("15-savolim nima edi?") aniq jami sonni ko'rsatishi SHART
        out_res = sql_engine.search_chat_fts5_memory(sid, "15-savolimda nima degandim?")
        self.assertTrue(out_res["triggered"])
        self.assertEqual(out_res["reason"], "ordinal_lookup")
        self.assertTrue(out_res["ordinal_meta"]["out_of_range"])
        self.assertIn("mavjud emas", out_res["chat_memory_block"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
