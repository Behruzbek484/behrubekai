"""
model_web_loop.py — 5.2-BOSQICH: Gibrid Model-Driven Web Search Loop.

`app.py` (`chat_stream_completion`) dan ajratilgan mustaqil modul:
- Model `<tool_call>{"name": "web_search", "arguments": {"query": "..."}}</tool_call>`
  chiqarganda ko'pi bilan 2 raund jonli qidiruv bajaradi.
- Natijalarni `<tool_response name="web_search">` shaklida byudjetga moslab (`enforce_4096_context_budget`)
  modelga qaytaradi va SSE oqimini davom ettiradi.
- `standard`/`auto` rejimida 2-bosqich allaqachon `<tool_response>` olgani uchun qayta og'ir
  `<think>` siklisiz tezkor va aniq javob chiqaradi (`think` rejimi esa `<think>` ni saqlaydi).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional


@dataclass
class ModelWebLoopResult:
    messages: List[Dict[str, str]]
    final_finish_reason: str
    source_verification: Dict[str, Any] = field(default_factory=dict)
    base_assistant_prefix_for_grace: str = ""
    ran_rounds: int = 0


def run_model_web_search_loop(
    *,
    state: ModelWebLoopResult,
    accumulated_text: List[str],
    raw_accumulated_text: List[str],
    ephemeral_search_hits: List[Dict[str, Any]],
    combined_sources: List[Dict[str, Any]],
    effective_web_search_query: str,
    should_run_live_web: bool,
    query_for_model: str,
    effective_sys_prompt: str,
    cleaned_history: List[Dict[str, str]],
    is_project_linked_chat: bool,
    session_id: str,
    my_session_req_id: int,
    my_stop_epoch: int,
    runtime: Any,
    web_timeout_sec: float,
    search_orchestrator: Any,
    knowledge_lane: str,
    ctx_size: int,
    min_gen_reserve_tokens: int,
    max_active_history: int,
    effective_thinking: bool,
    chat_run_mode: Optional[str],
    max_think_tokens: int,
    gen_temp: float,
    gen_repeat_penalty: float,
    gen_repeat: float,
    default_budget: int,
    stop_sequences: List[str],
    qwen3_no_think_prefix: str,
    empty_web_context: str,
    extract_queries_fn: Callable[..., List[str]],
    strip_tool_calls_fn: Callable[[str], str],
    canonicalize_url_fn: Callable[[str], str],
    verify_sources_fn: Callable[..., Dict[str, Any]],
    pack_hits_fn: Callable[..., str],
    enforce_budget_fn: Callable[..., Dict[str, Any]],
    enrich_sse_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    trace_sse_fn: Callable[..., str],
    make_status_stage_fn: Callable[..., str],
    clear_assistant_drafts_fn: Callable[[], None],
    make_raw_chatml_fn: Callable[[List[Dict[str, str]], str], str],
    run_stream_phase_fn: Callable[..., Generator[str, None, None]],
    extract_tool_calls_fn: Optional[Callable[..., List[Dict[str, str]]]] = None,
    rag_search_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    allow_web_search: bool = True,
    allow_rag_search: bool = True,
    max_rounds: int = 2,
) -> Generator[str, None, None]:
    """
    Model-driven `web_search` va `rag_search` tool siklini boshqaradi, SSE chunklarini
    yield qiladi va yakuniy holatni `state` ichida yangilaydi.
    """
    executed_tool_queries: set[tuple[str, str]] = set()
    if should_run_live_web and effective_web_search_query:
        executed_tool_queries.add(("web_search", effective_web_search_query.strip().lower()))

    model_tool_history_turns: List[Dict[str, str]] = []
    base_user_turn_content = (
        state.messages[-1]["content"]
        if state.messages and state.messages[-1].get("role") == "user"
        else query_for_model
    )
    use_pass2_think = bool(effective_thinking and chat_run_mode == "think")

    for _ws_round in range(1, max_rounds + 1):
        if state.final_finish_reason == "cancelled" or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
            break
        raw_pass_out = "".join(raw_accumulated_text)
        if extract_tool_calls_fn is not None:
            raw_tool_calls = extract_tool_calls_fn(raw_pass_out, max_calls=2)
        else:
            raw_tool_calls = [
                {"tool": "web_search", "query": mq}
                for mq in extract_queries_fn(raw_pass_out, max_queries=2)
            ]

        requested_calls: List[Dict[str, str]] = []
        for tc in raw_tool_calls:
            t_name = str(tc.get("tool") or "").strip().lower()
            t_query = str(tc.get("query") or "").strip()
            if not t_query:
                continue
            if t_name == "web_search" and allow_web_search:
                requested_calls.append({"tool": "web_search", "query": t_query})
            elif t_name == "rag_search" and allow_rag_search and rag_search_fn is not None:
                requested_calls.append({"tool": "rag_search", "query": t_query})

        if not requested_calls:
            # Agar model buzilgan `web_search` / `rag_search` `<tool_call>` JSON yozgan bo'lsa
            # (yoki javob bo'sh qolib `<tool_call>` bilan chiqsa), ko'pi bilan 1 marta qat'iy JSON format bilan qayta urinamiz.
            _raw_low = raw_pass_out.lower()
            _looks_like_broken_search_call = (
                "<tool_call>" in _raw_low
                and (allow_web_search or allow_rag_search)
                and (
                    "web_search" in _raw_low
                    or "rag_search" in _raw_low
                    or not strip_tool_calls_fn(raw_pass_out).strip()
                )
            )
            if (
                _looks_like_broken_search_call
                and not getattr(state, "_retried_bad_tool_json", False)
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
            ):
                state._retried_bad_tool_json = True  # type: ignore[attr-defined]
                retry_msgs = [
                    {"role": "system", "content": effective_sys_prompt},
                    *cleaned_history,
                    {"role": "user", "content": base_user_turn_content},
                    {
                        "role": "user",
                        "content": (
                            'Xato: oldingi <tool_call> JSON formati noto\'g\'ri edi. '
                            'Agar qidirish kerak bo\'lsa, FAQAT shu shaklda yoz: '
                            '<tool_call>{"name": "web_search", "arguments": {"query": "qisqa so\'rov"}}</tool_call>. '
                            'Aks holda <tool_call> siz to\'g\'ridan-to\'g\'ri javob ber.'
                        ),
                    },
                ]
                retry_b = enforce_budget_fn(
                    retry_msgs,
                    count_tokens_fn=runtime.count_prompt_tokens,
                    ctx_size=ctx_size,
                    min_gen_reserve_tokens=min_gen_reserve_tokens,
                    max_active_history=max_active_history,
                    current_query=query_for_model,
                    is_project_linked=is_project_linked_chat,
                )
                accumulated_text[:] = []
                raw_accumulated_text[:] = []
                clear_assistant_drafts_fn()
                yield f"data: {json.dumps({'type': 'replace_text', 'text': ''})}\n\n"
                retry_prompt = make_raw_chatml_fn(retry_b["messages"], qwen3_no_think_prefix)
                retry_est = runtime.count_prompt_tokens(retry_prompt) + 32
                retry_room = max(1, ctx_size - retry_est - 8)
                yield from run_stream_phase_fn(
                    retry_prompt,
                    min(default_budget, max(min(256, retry_room), retry_room)),
                    0.10,
                    gen_repeat,
                    stop_sequences,
                    strip_think_tags=True,
                    in_think_phase=False,
                )
                continue
            break

        new_calls: List[Dict[str, str]] = []
        for tc in requested_calls:
            tc_key = (tc["tool"], tc["query"].strip().lower())
            if tc_key[1] and tc_key not in executed_tool_queries:
                new_calls.append(tc)

        if not new_calls:
            # Model avvalgi qidiruv so'rovini aynan takrorlab bo'sh javob qoldirgan bo'lsa,
            # qo'shimcha so'rovsiz yakuniy javobni majburiy yozdiramiz (1 marta).
            visible_so_far = strip_tool_calls_fn("".join(accumulated_text)).strip()
            if visible_so_far:
                break
            dup_tool = requested_calls[0]["tool"]
            dup_query = requested_calls[0]["query"]
            model_tool_history_turns.append({
                "role": "assistant",
                "content": f'<tool_call>{{"name": {json.dumps(dup_tool)}, "arguments": {{"query": {json.dumps(dup_query, ensure_ascii=False)}}}}}</tool_call>',
            })
            model_tool_history_turns.append({
                "role": "user",
                "content": (
                    f'<tool_response name="{dup_tool}">\n'
                    "[Ushbu so'rov allaqachon bajarilgan. Boshqa `<tool_call>` chaqirmay, "
                    "mavjud manbalar asosida savolga aniq ism va sana bilan toza o'zbekcha yakuniy javob yoz; "
                    "fakt topilmagan bo'lsa \"Bu bo'yicha ishonchli ma'lumot topa olmadim\" de.]\n"
                    "</tool_response>"
                ),
            })
            state.ran_rounds += 1
        else:
            state.ran_rounds += 1
            round_web_hits: List[Dict[str, Any]] = []
            round_web_queries: List[str] = []
            round_rag_blocks: List[str] = []
            seen_round_urls: set[str] = set()
            existing_ephemeral_urls = {
                canonicalize_url_fn(str(h.get("url") or ""))
                for h in ephemeral_search_hits
                if h.get("url")
            }

            yield f"data: {json.dumps(enrich_sse_fn({'type': 'phase', 'phase': 'searching'}))}\n\n"
            for mq_idx, tc in enumerate(new_calls, start=1):
                if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                    state.final_finish_reason = "cancelled"
                    break
                tool_name = tc["tool"]
                mq = tc["query"]
                executed_tool_queries.add((tool_name, mq.strip().lower()))

                if tool_name == "rag_search" and rag_search_fn is not None:
                    yield make_status_stage_fn("reading", detail=f"Bilimlar bazasi: {mq[:56]}")
                    rag_call_id = f"rag-{_ws_round}-{mq_idx}"
                    yield trace_sse_fn(
                        "agent_tool_call",
                        call_id=rag_call_id,
                        step=_ws_round,
                        tool="rag_search",
                        args_preview=mq[:120],
                        scope="rag_search",
                        trigger_source="model_tool_call",
                    )
                    t_rag_mq = time.perf_counter()
                    rag_res = rag_search_fn(mq) or {}
                    rag_hits_local = list(rag_res.get("hits") or [])
                    rag_ctx_local = str(rag_res.get("context_block") or "").strip()
                    yield trace_sse_fn(
                        "agent_tool_result",
                        call_id=rag_call_id,
                        step=_ws_round,
                        tool="rag_search",
                        ok=bool(rag_hits_local or rag_ctx_local),
                        duration_ms=max(0, int((time.perf_counter() - t_rag_mq) * 1000)),
                        output_preview=f"{len(rag_hits_local)} ta oflayn manba topildi",
                    )
                    if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                        state.final_finish_reason = "cancelled"
                        break
                    existing_rag_keys = {
                        (str(s.get("title") or "").strip().lower(), str(s.get("source") or "").strip().lower())
                        for s in combined_sources
                    }
                    added_rag = False
                    for rh in rag_hits_local:
                        rkey = (str(rh.get("title") or "").strip().lower(), str(rh.get("source") or "").strip().lower())
                        if rkey not in existing_rag_keys:
                            existing_rag_keys.add(rkey)
                            combined_sources.append(rh)
                            added_rag = True
                    if added_rag and combined_sources:
                        yield f"data: {json.dumps({'type': 'fts_info', 'sources': len(combined_sources), 'hits': combined_sources})}\n\n"
                    if rag_ctx_local:
                        round_rag_blocks.append(rag_ctx_local)
                    elif rag_hits_local:
                        snippets = "\n".join(
                            f"- {h.get('title', 'Hujjat')}: {str(h.get('content') or '')[:320]}"
                            for h in rag_hits_local[:3]
                        )
                        if snippets:
                            round_rag_blocks.append(snippets)
                    else:
                        round_rag_blocks.append("[Oflayn bilimlar bazasida mos yozuv topilmadi]")
                    continue

                round_web_queries.append(mq)
                yield make_status_stage_fn("searching", detail=f"Qidirilmoqda: {mq[:60]}")
                ws_call_id = f"ws-{_ws_round}-{mq_idx}"
                yield trace_sse_fn(
                    "agent_tool_call",
                    call_id=ws_call_id,
                    step=_ws_round,
                    tool="web_search",
                    args_preview=mq[:120],
                    scope="web_search",
                    trigger_source="model_tool_call",
                )
                t_mq_start = time.perf_counter()
                m_orch_res = search_orchestrator.search(
                    mq,
                    knowledge_lane=knowledge_lane,
                    max_results=5,
                    timeout=web_timeout_sec,
                    allow_ephemeral_enrich=False,
                    rag_sources=combined_sources,
                    cancel_check=lambda: runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch),
                    session_id=session_id,
                    use_token_budget_packer=True,
                    max_context_tokens=900,
                    count_tokens_fn=runtime.count_prompt_tokens,
                )
                mq_hits = m_orch_res.to_legacy_hits()
                yield trace_sse_fn(
                    "agent_tool_result",
                    call_id=ws_call_id,
                    step=_ws_round,
                    tool="web_search",
                    ok=bool(mq_hits),
                    duration_ms=max(0, int((time.perf_counter() - t_mq_start) * 1000)),
                    output_preview=f"{len(mq_hits)} ta manba topildi",
                )

                if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                    state.final_finish_reason = "cancelled"
                    break

                for h in mq_hits:
                    u_canon = canonicalize_url_fn(str(h.get("url") or ""))
                    if u_canon and u_canon in seen_round_urls:
                        continue
                    if u_canon:
                        seen_round_urls.add(u_canon)
                    round_web_hits.append(h)
                    if not u_canon or u_canon not in existing_ephemeral_urls:
                        if u_canon:
                            existing_ephemeral_urls.add(u_canon)
                        ephemeral_search_hits.append(h)

            if state.final_finish_reason == "cancelled" or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                break

            if len(ephemeral_search_hits) > 8:
                del ephemeral_search_hits[8:]

            if round_web_queries:
                state.source_verification = verify_sources_fn(
                    round_web_queries[0],
                    combined_sources,
                    ephemeral_search_hits,
                    knowledge_lane=knowledge_lane,
                )
                if ephemeral_search_hits:
                    yield f"data: {json.dumps({'type': 'ephemeral_search_info', 'persisted': False, 'verified': bool(state.source_verification.get('verified')), 'trust_level': str(state.source_verification.get('trust_level') or 'web'), 'sources': len(ephemeral_search_hits), 'hits': [{'title': h.get('title', ''), 'url': h.get('url', ''), 'source': h.get('source', '')} for h in ephemeral_search_hits]})}\n\n"
                    dom_prev_m: List[str] = []
                    for h in ephemeral_search_hits:
                        s_d = str(h.get("source") or "").strip()
                        if s_d and s_d not in dom_prev_m:
                            dom_prev_m.append(s_d)
                    dom_str_m = ", ".join(dom_prev_m[:3])
                    yield make_status_stage_fn(
                        "searching",
                        detail=f"{dom_str_m} ({len(ephemeral_search_hits)} ta manba)" if dom_str_m else f"{len(ephemeral_search_hits)} ta manba",
                    )

            response_blocks: List[str] = []
            if round_rag_blocks:
                rag_joined = "\n\n".join(round_rag_blocks)
                response_blocks.append(f'<tool_response name="rag_search">\n{rag_joined}\n</tool_response>')
            if round_web_queries:
                round_ctx_block = (
                    pack_hits_fn(
                        round_web_queries[0],
                        round_web_hits[:3],
                        max_tokens=720,
                        table_max_tokens=900,
                        count_tokens_fn=runtime.count_prompt_tokens,
                    )
                    if round_web_hits
                    else empty_web_context
                )
                response_blocks.append(f'<tool_response name="web_search">\n{round_ctx_block}\n</tool_response>')

            tool_calls_repr = "\n".join(
                f'<tool_call>{{"name": {json.dumps(tc["tool"])}, "arguments": {{"query": {json.dumps(tc["query"], ensure_ascii=False)}}}}}</tool_call>'
                for tc in new_calls
            )
            if _ws_round < max_rounds:
                round_directive = (
                    "Endi yuqoridagi qidiruv natijalari asosida savolga (kim, kimni, qachon, qayerda, qancha) "
                    "manbadagi aniq ism va sana bilan to'g'ridan-to'g'ri, toza o'zbekcha yakuniy javob yoz. "
                    "Agar bu natijalar ham hali boshqa mavzu bo'lsa yoki aniq fakt yetishmasa, yana ko'pi bilan 1 marta "
                    'boshqacha/aniqroq `<tool_call>{"name": "web_search", "arguments": {"query": "..."}}</tool_call>` chaqirishing mumkin; '
                    "aks holda `<tool_call>` yozmasdan to'g'ridan-to'g'ri yakuniy javob ber."
                )
            else:
                round_directive = (
                    "Bu oxirgi qidiruv bosqichi. Boshqa HECH QANDAY `<tool_call>` yozma! "
                    "Faqat yuqoridagi natijalar asosida savoldagi asosiy shaxs/raqib/sana/raqamlarni tushirib qoldirmasdan "
                    "toza o'zbekcha yakuniy javob ber; agar ishonchli fakt topilmagan bo'lsa, nom/sana to'qimasdan "
                    "\"Bu bo'yicha ishonchli ma'lumot topa olmadim\" deb javob ber."
                )
            model_tool_history_turns.append({"role": "assistant", "content": tool_calls_repr})
            model_tool_history_turns.append({
                "role": "user",
                "content": "\n\n".join(response_blocks) + f"\n\n{round_directive}",
            })

        raw_ws_followup_messages: List[Dict[str, str]] = [
            {"role": "system", "content": effective_sys_prompt},
            *cleaned_history,
            {"role": "user", "content": base_user_turn_content},
            *model_tool_history_turns,
        ]
        ws_budget_info = enforce_budget_fn(
            raw_ws_followup_messages,
            count_tokens_fn=runtime.count_prompt_tokens,
            ctx_size=ctx_size,
            min_gen_reserve_tokens=min_gen_reserve_tokens,
            max_active_history=max_active_history,
            current_query=query_for_model,
            is_project_linked=is_project_linked_chat,
        )
        ws_followup_messages = ws_budget_info["messages"]
        state.messages = ws_followup_messages

        accumulated_text[:] = []
        raw_accumulated_text[:] = []
        clear_assistant_drafts_fn()
        yield f"data: {json.dumps({'type': 'replace_text', 'text': ''})}\n\n"
        yield make_status_stage_fn("generating", detail="Manbalar asosida javob yozilmoqda...")

        state.final_finish_reason = "stop"
        if use_pass2_think:
            open_ws_think = "<think>\n"
            accumulated_text.append(open_ws_think)
            yield f"data: {json.dumps({'type': 'token', 'text': open_ws_think})}\n\n"
            ws_p1_prompt = make_raw_chatml_fn(ws_followup_messages, open_ws_think)
            ws_p1_est = runtime.count_prompt_tokens(ws_p1_prompt) + 32
            ws_p1_room = max(1, (ctx_size - ws_p1_est - 8) // 3)
            ws_think_budget = min(max_think_tokens, 256, max(min(128, ws_p1_room), ws_p1_room))
            yield from run_stream_phase_fn(
                ws_p1_prompt,
                ws_think_budget,
                gen_temp,
                gen_repeat_penalty,
                ["</think>", "<|im_end|>", "<|endoftext|>", "<|im_start|>"],
                strip_think_tags=False,
                in_think_phase=True,
            )
            if state.final_finish_reason == "cancelled" or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                accumulated_text.append("\n</think>\n")
            else:
                close_ws_think = "\n</think>\n\n"
                accumulated_text.append(close_ws_think)
                yield f"data: {json.dumps({'type': 'token', 'text': close_ws_think})}\n\n"
                ws_p2_prefix = "".join(accumulated_text)
                ws_p2_prompt = make_raw_chatml_fn(ws_followup_messages, ws_p2_prefix)
                ws_p2_est = runtime.count_prompt_tokens(ws_p2_prompt) + 32
                ws_p2_room = max(1, ctx_size - ws_p2_est - 8)
                ws_p2_budget = min(default_budget, max(min(384, ws_p2_room), ws_p2_room))
                state.final_finish_reason = "stop"
                state.base_assistant_prefix_for_grace = ""
                yield from run_stream_phase_fn(
                    ws_p2_prompt,
                    ws_p2_budget,
                    gen_temp,
                    gen_repeat,
                    stop_sequences,
                    strip_think_tags=True,
                    in_think_phase=False,
                )
        else:
            ws_prompt = make_raw_chatml_fn(ws_followup_messages, qwen3_no_think_prefix)
            ws_est_tok = runtime.count_prompt_tokens(ws_prompt) + 32
            ws_room = max(1, ctx_size - ws_est_tok - 8)
            ws_budget = min(default_budget, max(min(384, ws_room), ws_room))
            state.base_assistant_prefix_for_grace = qwen3_no_think_prefix
            yield from run_stream_phase_fn(
                ws_prompt,
                ws_budget,
                gen_temp,
                gen_repeat,
                stop_sequences,
                strip_think_tags=True,
                in_think_phase=False,
            )

        if not new_calls:
            break

    if (
        state.ran_rounds > 0
        and state.final_finish_reason != "cancelled"
        and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
        and not strip_tool_calls_fn("".join(accumulated_text)).strip()
    ):
        fallback_ws_msg = "Bu bo'yicha ishonchli ma'lumot topa olmadim."
        accumulated_text.append(fallback_ws_msg)
        yield f"data: {json.dumps({'type': 'token', 'text': fallback_ws_msg})}\n\n"
