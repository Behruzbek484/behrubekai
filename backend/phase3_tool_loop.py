"""
phase3_tool_loop.py — PHASE 3: Xavfsiz READ-ONLY Tool Execution Loop.

`app.py` (`chat_stream_completion`) dan ajratilgan mustaqil modul:
- Virtual workspace (`workspace_read`), foydalanuvchi ruxsatiga bog'langan Host Repo (`host_repo`)
  va uzoq chat xotirasi (`chat_memory`) doirasini (`scope`) tanlaydi.
- Host repo ruxsatsiz bo'lsa, hech qanday host faylini o'qimasdan `permission_required` SSE yuboradi.
- ReAct agent siklini xavfsiz bekor qilish (`_LlamaEvalCancelled`), KV-cache tozalash va trace eventlar bilan boshqaradi.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple


@dataclass
class Phase3LoopResult:
    ran_loop: bool = False
    finish_reason: str = "stop"
    mutated_paths: Optional[List[str]] = None
    first_token_ts: Optional[float] = None


def resolve_phase3_target_scope(
    *,
    phase3_step_cap: int,
    continue_last: bool,
    is_davom_et_msg: bool,
    is_tiny_greeting: bool,
    is_underspecified_clarify: bool,
    is_host_repo_req_early: bool,
    effective_workspace_active: bool,
    route_mode: str,
    has_nonempty_workspace_files: bool,
    has_active_project: bool,
    has_preview_errors: bool,
    is_ephemeral_session: bool,
    is_webapp_req: bool,
    has_older_evicted_history: bool,
    is_memory_recall_query: bool,
    is_ordinal_memory_recall: bool,
    scope_host_repo: str,
    scope_virtual: str,
    scope_chat_memory: str,
) -> Optional[str]:
    """Phase 3 read-only tool loop qaysi scope uchun yoqilishini aniqlaydi."""
    if (
        phase3_step_cap <= 0
        or continue_last
        or is_davom_et_msg
        or is_tiny_greeting
        or is_underspecified_clarify
    ):
        return None
    if is_host_repo_req_early:
        return scope_host_repo
    if (
        effective_workspace_active
        and route_mode == "workspace_read"
        and (has_nonempty_workspace_files or has_active_project or has_preview_errors)
    ):
        return scope_virtual
    if (
        not is_ephemeral_session
        and not effective_workspace_active
        and not is_webapp_req
        and has_older_evicted_history
        and is_memory_recall_query
        and not is_ordinal_memory_recall
    ):
        return scope_chat_memory
    return None


def run_phase3_readonly_tool_loop(
    *,
    state: Phase3LoopResult,
    target_scope: Optional[str],
    phase3_mode_for_cap: str,
    phase3_step_cap: int,
    messages: List[Dict[str, str]],
    accumulated_text: List[str],
    raw_accumulated_text: List[str],
    session_id: str,
    active_project_id: Optional[int],
    my_session_req_id: int,
    my_stop_epoch: int,
    t_start: float,
    estimated_prompt_tokens: int,
    available_ctx_tokens: int,
    budget_info: Dict[str, Any],
    query_for_model: str,
    is_project_linked_chat: bool,
    ctx_size: int,
    min_gen_reserve_tokens: int,
    max_active_history: int,
    max_tokens_budget: int,
    model_name: str,
    llm: Any,
    runtime: Any,
    gen_temp: float,
    gen_top_p: float,
    gen_min_p: float,
    gen_top_k: int,
    gen_repeat: float,
    repeat_last_n: int,
    gen_presence: float,
    gen_frequency: float,
    stop_sequences: List[str],
    cancel_criteria: Any,
    qwen3_no_think_prefix: str,
    preflight_live_ws_map: Optional[Dict[str, str]],
    active_proj: Optional[Dict[str, Any]],
    req_workspace_files: Optional[Dict[str, str]],
    preview_err_list: List[str],
    permission_manager: Any,
    scope_host_repo: str,
    scope_virtual: str,
    scope_chat_memory: str,
    host_repo_toolset_cls: Any,
    chat_history_toolset_cls: Any,
    agent_toolset_cls: Any,
    workspace_sandbox_cls: Any,
    eval_cancelled_exc: type[BaseException],
    search_authorized_chat_history_fn: Callable[..., Dict[str, Any]],
    create_completion_safe_fn: Callable[..., Any],
    sanitize_uzbek_stream_token_fn: Callable[[str], str],
    enforce_budget_fn: Callable[..., Dict[str, Any]],
    make_raw_chatml_fn: Callable[[List[Dict[str, str]], str], str],
    run_react_agent_loop_fn: Callable[..., Generator[Dict[str, Any], None, Dict[str, Any]]],
    enrich_sse_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    trace_ms_fn: Callable[[], int],
    trace_sse_fn: Callable[..., str],
    open_trace_stage_fn: Callable[..., str],
    close_trace_stage_fn: Callable[..., str],
    make_status_stage_fn: Callable[..., str],
    flush_assistant_draft_fn: Callable[..., None],
) -> Generator[str, None, None]:
    """
    Phase 3 read-only tool loopni bajaradi (ruxsat tekshiruvi + ReAct sikli + SSE oqimlash)
    va natijalarni `state` ga yozadi.
    """
    if not target_scope:
        return

    if target_scope == scope_host_repo and not permission_manager.has_host_repo_read_grant(session_id):
        # Default DENIED: ruxsat berilmaguncha HECH QANDAY host fayli o'qilmaydi!
        host_req_res = permission_manager.request_host_repo_read_approval(
            session_id=session_id,
            reason=(
                "Murod Studio'ning asosiy loyiha kod bazasini (host repo) "
                "faqat o'qish (read-only) rejimida tahlil qilish va real fayl/funksiya nomlarini tekshirish."
            ),
        )
        host_approval = host_req_res.get("approval") or host_req_res
        yield f"data: {json.dumps({'type': 'permission_required', 'approval': host_approval}, ensure_ascii=False)}\n\n"
        yield trace_sse_fn(
            "agent_permission_required",
            approval_id=str(host_approval.get("approval_id") or host_approval.get("id") or ""),
            scope=scope_host_repo,
            tool=str(host_approval.get("tool_name") or host_approval.get("tool") or "host_repo_read"),
            reason=str(host_approval.get("reason") or ""),
        )
        perm_notice_text = (
            "🔒 **Host repozitoriyga kirish uchun ruxsat talab qilinadi (Faqat o'qish).**\n\n"
            "Murod Studio'ning asosiy kod bazasidagi (`src/`, `backend/`, `server.ts`) fayllarni o'qishdan oldin "
            "server darajasida foydalanuvchi tasdig'i shart. Hozircha hech qanday host fayli o'qilmadi va hech narsa o'zgartirilmadi.\n\n"
            "Quyidagi ruxsat kartasidan **«Ruxsat berish (Faqat o'qish)»** tugmasini bosing — shundan so'ng real fayl va funksiyalar asosida tahlilni bajaraman."
        )
        accumulated_text.append(perm_notice_text)
        yield f"data: {json.dumps({'type': 'token', 'text': perm_notice_text}, ensure_ascii=False)}\n\n"
        flush_assistant_draft_fn(force=True)
        state.finish_reason = "stop"
        state.ran_loop = True
        return

    if target_scope not in (scope_virtual, scope_host_repo, scope_chat_memory):
        return

    state.ran_loop = True

    def _phase3_search_memory_fn(q_mem: str, lim_mem: int = 5) -> Dict[str, Any]:
        return search_authorized_chat_history_fn(
            session_id=session_id,
            query=q_mem,
            project_id=active_project_id,
            top_k=lim_mem,
            include_related_sessions=bool(active_project_id is not None),
            exclude_recent=1,
        )

    if target_scope == scope_host_repo:
        phase3_toolset: Any = host_repo_toolset_cls(
            preview_errors=preview_err_list,
            search_memory_fn=_phase3_search_memory_fn,
        )
    elif target_scope == scope_chat_memory:
        phase3_toolset = chat_history_toolset_cls(
            search_memory_fn=_phase3_search_memory_fn,
        )
    else:
        ws_files_ro = dict(
            preflight_live_ws_map
            or (active_proj.get("files") if active_proj else None)
            or req_workspace_files
            or {}
        )
        sb_ro = workspace_sandbox_cls(
            f"ro_{session_id}",
            initial_files=ws_files_ro,
            is_cancelled_fn=lambda: runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch),
        )
        phase3_toolset = agent_toolset_cls(
            sb_ro,
            allow_file_mutations=False,
            preview_errors=preview_err_list,
            search_memory_fn=_phase3_search_memory_fn,
        )

    base_msg_count_phase3 = len(messages)

    def _phase3_llm_step_fn(
        step_msgs: List[Dict[str, str]],
        step_max_tok: int,
        step_temp: float,
    ) -> Tuple[str, str]:
        if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
            return "", "cancelled"
        # Phase 3.1: Joriy user xabari + barcha ko'p-qadamli `<tool_call>`/`<tool_response>`
        # natijalari hech qachon "eski tarix" sifatida kesilib ketmasin!
        active_loop_tail_n = max(1, len(step_msgs) - base_msg_count_phase3 + 1)
        budgeted_step = enforce_budget_fn(
            step_msgs,
            count_tokens_fn=runtime.count_prompt_tokens,
            ctx_size=ctx_size,
            min_gen_reserve_tokens=min_gen_reserve_tokens,
            max_active_history=max_active_history,
            current_query=query_for_model,
            is_project_linked=is_project_linked_chat,
            preserve_tail_messages=active_loop_tail_n,
        )
        msgs_fit = budgeted_step["messages"]
        step_prompt = make_raw_chatml_fn(msgs_fit, qwen3_no_think_prefix)
        step_prompt_tok = runtime.count_prompt_tokens(step_prompt) + 24
        step_room = max(64, ctx_size - step_prompt_tok - 16)
        eff_step_tok = min(int(step_max_tok), step_room)
        out_chunks: List[str] = []
        step_reason = "stop"
        stream_step = None
        try:
            stream_step = create_completion_safe_fn(
                llm,
                prompt=step_prompt,
                max_tokens=eff_step_tok,
                stream=True,
                temperature=min(float(step_temp), 0.35),
                top_p=gen_top_p,
                min_p=gen_min_p,
                top_k=gen_top_k,
                repeat_penalty=gen_repeat,
                repeat_last_n=repeat_last_n,
                presence_penalty=gen_presence,
                frequency_penalty=gen_frequency,
                stop=stop_sequences,
                stopping_criteria=cancel_criteria,
            )
            for chunk in stream_step:
                if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                    step_reason = "cancelled"
                    break
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                tok_txt = delta.get("content", "") if delta else choices[0].get("text", "")
                if choices[0].get("finish_reason"):
                    step_reason = choices[0].get("finish_reason")
                if tok_txt:
                    if state.first_token_ts is None:
                        state.first_token_ts = time.time()
                    out_chunks.append(sanitize_uzbek_stream_token_fn(tok_txt))
        except eval_cancelled_exc:
            step_reason = "cancelled"
        finally:
            close_s = getattr(stream_step, "close", None) if stream_step is not None else None
            if callable(close_s):
                try:
                    close_s()
                except Exception:
                    pass
            if hasattr(llm, "_requires_eval"):
                llm._requires_eval = True
            if step_reason == "cancelled" and hasattr(llm, "reset"):
                try:
                    llm.reset()
                except Exception:
                    runtime.pending_kv_reset = True
        return "".join(out_chunks), step_reason

    yield make_status_stage_fn(
        "reading",
        detail=(
            "Host kod bazasi (faqat o'qish) tahlil qilinmoqda..."
            if target_scope == scope_host_repo
            else (
                "Oldingi suhbat tarixi qidirilmoqda..."
                if target_scope == scope_chat_memory
                else "Loyiha fayllari (faqat o'qish) tahlil qilinmoqda..."
            )
        ),
    )
    t_react_llm_start = time.perf_counter()
    yield trace_sse_fn(
        "agent_llm_started",
        phase="react_step",
        model=model_name,
        prompt_tokens=estimated_prompt_tokens,
        available_generation_tokens=available_ctx_tokens,
        compacted=bool(budget_info.get("compacted")),
        dropped_sections=list(budget_info.get("dropped_sections") or []),
        section_tokens=dict(budget_info.get("section_tokens") or {}),
        thinking_enabled=False,
    )
    react_gen = run_react_agent_loop_fn(
        llm_generate_fn=_phase3_llm_step_fn,
        base_messages=messages,
        toolset=phase3_toolset,
        user_intent_anchor=query_for_model,
        max_steps=phase3_step_cap,
        step_max_tokens=min(max_tokens_budget, 1400),
        base_temp=min(gen_temp, 0.30),
        is_cancelled_fn=lambda: runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch),
        ephemeral_search_enabled=False,
        ephemeral_exec_mode=False,
        batch_verify_mode=False,
        chat_run_mode=phase3_mode_for_cap,
        permission_manager=permission_manager,
        session_id=session_id,
        tool_scope=target_scope,
    )
    react_ret: Dict[str, Any] = {}
    emitted_react_gen_stage = False
    tool_call_started_ms: Dict[str, int] = {}
    try:
        while True:
            ev = next(react_gen)
            ev_type = ev.get("type")
            if ev_type == "token":
                tok_t = str(ev.get("text") or "")
                if tok_t:
                    if not emitted_react_gen_stage:
                        emitted_react_gen_stage = True
                        yield make_status_stage_fn("generating", detail="Javob yozilmoqda...")
                        yield open_trace_stage_fn(
                            "generating",
                            label="Javob yozilmoqda",
                            trigger_source="react_agent",
                        )
                    accumulated_text.append(tok_t)
                    raw_accumulated_text.append(tok_t)
                    yield f"data: {json.dumps({'type': 'token', 'text': tok_t}, ensure_ascii=False)}\n\n"
            elif ev_type == "replace_text":
                rep_t = str(ev.get("text") or "")
                accumulated_text[:] = [rep_t] if rep_t else []
                raw_accumulated_text[:] = [rep_t] if rep_t else []
                yield f"data: {json.dumps({'type': 'replace_text', 'text': rep_t}, ensure_ascii=False)}\n\n"
            elif ev_type == "permission_required":
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                appr_obj = ev.get("approval") if isinstance(ev.get("approval"), dict) else {}
                yield trace_sse_fn(
                    "agent_permission_required",
                    approval_id=str(appr_obj.get("approval_id") or appr_obj.get("id") or ""),
                    scope=str(appr_obj.get("scope") or target_scope),
                    tool=str(appr_obj.get("tool_name") or appr_obj.get("tool") or "host_repo_read"),
                    reason=str(appr_obj.get("reason") or ""),
                )
            elif ev_type == "agent_step":
                yield f"data: {json.dumps(enrich_sse_fn(ev), ensure_ascii=False)}\n\n"
                st_tool = str(ev.get("tool") or "")
                st_num = int(ev.get("step") or 1)
                st_status = str(ev.get("status") or "")
                st_call_id = f"call-{st_num}-{st_tool}"
                if st_status == "running":
                    tool_call_started_ms[st_call_id] = trace_ms_fn()
                    if st_tool in ("list_files", "search_in_files", "search_chat_history"):
                        yield make_status_stage_fn(
                            "searching",
                            detail=f"{st_tool}: {str(ev.get('args_preview') or '')[:60]}",
                        )
                    elif st_tool in ("read_file", "get_workspace_errors"):
                        yield make_status_stage_fn(
                            "reading",
                            detail=f"{st_tool}: {str(ev.get('args_preview') or '')[:60]}",
                        )
                    yield trace_sse_fn(
                        "agent_tool_call",
                        call_id=st_call_id,
                        step=st_num,
                        tool=st_tool,
                        args_preview=str(ev.get("args_preview") or ""),
                        scope=target_scope,
                        trigger_source="react_agent",
                    )
                elif st_status in ("done", "error"):
                    st_dur = (
                        int(ev.get("duration_ms"))
                        if ev.get("duration_ms") is not None
                        else max(0, trace_ms_fn() - tool_call_started_ms.get(st_call_id, trace_ms_fn()))
                    )
                    st_ok = bool(ev.get("ok", True))
                    st_out = str(ev.get("output") or "")
                    yield trace_sse_fn(
                        "agent_tool_result",
                        call_id=st_call_id,
                        step=st_num,
                        tool=st_tool,
                        ok=st_ok,
                        duration_ms=st_dur,
                        output_preview=st_out[:240],
                        error_message=(st_out[:200] if not st_ok else None),
                    )
            elif ev_type == "phase":
                yield f"data: {json.dumps(enrich_sse_fn(ev), ensure_ascii=False)}\n\n"
            else:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
    except StopIteration as stop_it:
        if isinstance(stop_it.value, dict):
            react_ret = stop_it.value

    if emitted_react_gen_stage:
        yield close_trace_stage_fn("generating")
    state.finish_reason = str(react_ret.get("finish_reason") or "stop")
    if isinstance(react_ret.get("mutated_paths"), list):
        state.mutated_paths = [str(p) for p in react_ret["mutated_paths"] if p]
    yield trace_sse_fn(
        "agent_llm_completed",
        phase="react_step",
        duration_ms=max(0, int((time.perf_counter() - t_react_llm_start) * 1000)),
        first_token_ms=(
            max(0, int((state.first_token_ts - t_start) * 1000))
            if state.first_token_ts
            else None
        ),
        finish_reason=state.finish_reason,
        output_chars=sum(len(x) for x in accumulated_text),
    )
    flush_assistant_draft_fn(force=True)
