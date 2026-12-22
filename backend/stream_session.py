"""
stream_session.py — Chat SSE oqimi uchun mustaqil izchil yordamchilar.

`app.py` (`chat_stream_completion`) dan ajratilgan modul:
- `StreamTraceEmitter`: trace va `status_stage` SSE hodisalari emitteri.
- `StreamReplyPersister`: draft saqlash, to'xtatilgan javobni tozalash, davom ettirish birlashtiruvi va DB yozuvi.
- `StreamPhaseState` & `run_stream_phase_loop`: bitta generatsiya bosqichini (`_run_stream_phase`)
  boshqarish, tag-filtr, workspace jonli kuzatuvchisi, takrorlanish himoyasi va KV tiklanishi.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple


class StreamTraceEmitter:
    """SSE execution trace (`agent_stage_*`, `agent_*`) va `status_stage` emitteri."""

    def __init__(self, *, trace_id: str, t_start: float, ui_run_mode: str) -> None:
        self.trace_id = trace_id
        self.t_start = t_start
        self.ui_run_mode = ui_run_mode
        self.stage_start_ms: Dict[str, int] = {}

    def trace_ms(self) -> int:
        return max(0, int((time.time() - self.t_start) * 1000))

    def trace_sse(self, event_type: str, **fields: Any) -> str:
        payload: Dict[str, Any] = {
            "type": event_type,
            "trace_id": self.trace_id,
            "ts_ms": self.trace_ms(),
        }
        for fk, fv in fields.items():
            if fv is not None:
                payload[fk] = fv
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def open_stage(
        self,
        stage: str,
        *,
        label: str = "",
        detail: str = "",
        trigger_source: str = "pipeline",
    ) -> str:
        now_ms = self.trace_ms()
        self.stage_start_ms[stage] = now_ms
        return self.trace_sse(
            "agent_stage_started",
            stage_id=stage,
            stage=stage,
            label=label or stage,
            detail=detail,
            trigger_source=trigger_source,
            started_at_ms=now_ms,
            started_epoch_ms=int(time.time() * 1000),
        )

    def close_stage(self, stage: str, *, detail: str = "") -> str:
        now_ms = self.trace_ms()
        st_ms = self.stage_start_ms.pop(stage, now_ms)
        return self.trace_sse(
            "agent_stage_completed",
            stage_id=stage,
            stage=stage,
            duration_ms=max(0, now_ms - st_ms),
            detail=detail,
        )

    def fail_stage(self, stage: str, *, error_message: str = "") -> str:
        now_ms = self.trace_ms()
        st_ms = self.stage_start_ms.pop(stage, now_ms)
        return self.trace_sse(
            "agent_stage_failed",
            stage_id=stage,
            stage=stage,
            duration_ms=max(0, now_ms - st_ms),
            error_message=error_message,
        )

    def status_stage(self, stage: str, detail: str = "", error_message: str = "") -> str:
        payload: Dict[str, Any] = {
            "type": "status_stage",
            "stage": stage,
            "mode": self.ui_run_mode,
        }
        if detail:
            payload["detail"] = detail
        if error_message:
            payload["error_message"] = error_message
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class StreamReplyPersister:
    """Oqim davomida assistant draftlarini va yakuniy javobni xavfsiz bazaga saqlaydi."""

    def __init__(
        self,
        *,
        session_id: str,
        query: str,
        should_save_user_msg: bool,
        is_ephemeral_session: bool,
        continue_last: bool,
        persisted_user_sessions: set[str],
        user_msg_ids: Dict[str, int],
        sanitize_internal_fn: Callable[[str], str],
        strip_tool_calls_fn: Callable[[str], str],
        merge_continuation_fn: Callable[[str, str], str],
        format_error_fn: Callable[[BaseException], str],
        get_chat_history_fn: Callable[..., List[Dict[str, Any]]],
        create_msg_returning_id_fn: Callable[[str, str, str], int],
        update_msg_by_id_fn: Callable[[int, str, str], bool],
        update_last_assistant_fn: Callable[[str, str], bool],
        delete_msg_by_id_fn: Callable[[int, str], Any],
        get_last_assistant_record_fn: Callable[[str], Optional[tuple]],
        sync_session_memory_fn: Callable[[str, str], Any],
        update_session_memory_structured_fn: Callable[[str, List[Dict[str, Any]]], Any],
        initial_active_proj: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.session_id = session_id
        self.query = query
        self.should_save_user_msg = should_save_user_msg
        self.is_ephemeral_session = is_ephemeral_session
        self.continue_last = continue_last
        self.persisted_user_sessions = persisted_user_sessions
        self.user_msg_ids = user_msg_ids
        self.sanitize_internal_fn = sanitize_internal_fn
        self.strip_tool_calls_fn = strip_tool_calls_fn
        self.merge_continuation_fn = merge_continuation_fn
        self.format_error_fn = format_error_fn
        self.get_chat_history_fn = get_chat_history_fn
        self.create_msg_returning_id_fn = create_msg_returning_id_fn
        self.update_msg_by_id_fn = update_msg_by_id_fn
        self.update_last_assistant_fn = update_last_assistant_fn
        self.delete_msg_by_id_fn = delete_msg_by_id_fn
        self.get_last_assistant_record_fn = get_last_assistant_record_fn
        self.sync_session_memory_fn = sync_session_memory_fn
        self.update_session_memory_structured_fn = update_session_memory_structured_fn

        self.saved_to_db = False
        self.user_saved_to_db = False
        self.assistant_saved_in_turn = False
        self.last_persist_error = ""
        self.draft_msg_ids: Dict[str, int] = {}
        self.continue_base_records: Dict[str, tuple] = {}
        self.last_flushed_char_len = 0

        if continue_last and not is_ephemeral_session:
            init_targets = [session_id]
            if initial_active_proj and initial_active_proj.get("id"):
                p_sid = f"project_{initial_active_proj['id']}"
                if p_sid not in init_targets:
                    init_targets.append(p_sid)
            for sid_init in init_targets:
                try:
                    rec_init = self.get_last_assistant_record_fn(sid_init)
                    if rec_init:
                        self.continue_base_records[sid_init] = rec_init
                except Exception:
                    pass

    def session_already_has_recent_user_msg(self, sid: str, user_text: str) -> bool:
        if not user_text:
            return False
        try:
            recent_rows = self.get_chat_history_fn(sid, limit=12)
        except Exception:
            return False
        target = user_text.strip()
        for row in reversed(recent_rows):
            if row.get("role") == "user":
                return (row.get("content") or "").strip() == target
        return False

    def flush_draft(
        self,
        accumulated_text: List[str],
        *,
        mutable_active_proj: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> None:
        if self.is_ephemeral_session or self.saved_to_db:
            return
        raw_draft = self.sanitize_internal_fn(
            self.strip_tool_calls_fn("".join(accumulated_text))
        ).strip()
        if not raw_draft:
            return
        if not force and (len(raw_draft) - self.last_flushed_char_len) < 200:
            return
        target_sessions = [self.session_id]
        if mutable_active_proj and mutable_active_proj.get("id"):
            proj_sid = f"project_{mutable_active_proj['id']}"
            if proj_sid not in target_sessions:
                target_sessions.append(proj_sid)
        for sid_target in target_sessions:
            try:
                if self.should_save_user_msg and sid_target not in self.persisted_user_sessions:
                    if not self.session_already_has_recent_user_msg(sid_target, self.query):
                        _uid_fl = self.create_msg_returning_id_fn(sid_target, "user", self.query)
                        if _uid_fl > 0:
                            self.user_msg_ids[sid_target] = _uid_fl
                    self.persisted_user_sessions.add(sid_target)
                    self.user_saved_to_db = True
                if self.continue_last:
                    if sid_target not in self.continue_base_records:
                        rec = self.get_last_assistant_record_fn(sid_target)
                        if rec:
                            self.continue_base_records[sid_target] = rec
                    base_rec = self.continue_base_records.get(sid_target)
                    if base_rec:
                        merged_body = self.merge_continuation_fn(base_rec[1], raw_draft)
                        self.update_msg_by_id_fn(base_rec[0], sid_target, merged_body)
                        self.assistant_saved_in_turn = True
                        continue
                existing_draft_id = self.draft_msg_ids.get(sid_target)
                if existing_draft_id:
                    if not self.update_msg_by_id_fn(existing_draft_id, sid_target, raw_draft):
                        self.draft_msg_ids[sid_target] = self.create_msg_returning_id_fn(
                            sid_target, "assistant", raw_draft
                        )
                else:
                    self.draft_msg_ids[sid_target] = self.create_msg_returning_id_fn(
                        sid_target, "assistant", raw_draft
                    )
                self.assistant_saved_in_turn = True
            except Exception:
                pass
        self.last_flushed_char_len = len(raw_draft)

    def clear_drafts(self) -> None:
        self.last_flushed_char_len = 0
        if self.is_ephemeral_session or self.continue_last:
            return
        for sid_target, draft_id in list(self.draft_msg_ids.items()):
            if draft_id:
                try:
                    self.delete_msg_by_id_fn(draft_id, sid_target)
                except Exception:
                    pass
            self.draft_msg_ids.pop(sid_target, None)

    def persist_reply(
        self,
        accumulated_text: List[str],
        *,
        was_cancelled: bool,
        mutable_active_proj: Optional[Dict[str, Any]] = None,
        force_update: bool = False,
    ) -> None:
        if (self.saved_to_db and not force_update) or self.is_ephemeral_session:
            return
        final_reply = self.sanitize_internal_fn(
            self.strip_tool_calls_fn("".join(accumulated_text))
        )
        if was_cancelled:
            visible_without_closed_think = re.sub(
                r"<think>[\s\S]*?</think>", "", final_reply, flags=re.IGNORECASE
            )
            visible_clean = re.sub(
                r"<think>[\s\S]*$", "", visible_without_closed_think, flags=re.IGNORECASE
            ).strip()
            if not visible_clean:
                final_reply = "*(Javob to'xtatildi)*"
            else:
                if (
                    "<think>" in final_reply.lower()
                    and final_reply.lower().count("<think>") > final_reply.lower().count("</think>")
                ):
                    final_reply = re.sub(
                        r"<think>[\s\S]*$", "", final_reply, flags=re.IGNORECASE
                    ).strip()
                if final_reply.count("```") % 2 == 1:
                    if re.search(r"```[a-zA-Z0-9_+-]*\s*$", final_reply):
                        final_reply = re.sub(
                            r"\n?```[a-zA-Z0-9_+-]*\s*$", "", final_reply
                        ).rstrip()
                    else:
                        final_reply = final_reply.rstrip() + "\n```"
                final_reply = final_reply.rstrip() + "\n\n*(To'xtatildi)*"

        target_sessions = [self.session_id]
        if mutable_active_proj and mutable_active_proj.get("id"):
            proj_sid = f"project_{mutable_active_proj['id']}"
            if proj_sid not in target_sessions:
                try:
                    self.sync_session_memory_fn(self.session_id, proj_sid)
                except Exception:
                    pass
                if (
                    self.session_id in self.persisted_user_sessions
                    and self.session_already_has_recent_user_msg(proj_sid, self.query)
                ):
                    self.persisted_user_sessions.add(proj_sid)
                target_sessions.append(proj_sid)

        if not final_reply.strip():
            self.saved_to_db = True
            if not self.continue_last:
                for sid_target in target_sessions:
                    draft_id = self.draft_msg_ids.pop(sid_target, None)
                    if draft_id:
                        try:
                            self.delete_msg_by_id_fn(draft_id, sid_target)
                        except Exception:
                            pass
            return

        self.saved_to_db = True
        for sid_target in target_sessions:
            try:
                if self.should_save_user_msg and sid_target not in self.persisted_user_sessions:
                    if not self.session_already_has_recent_user_msg(sid_target, self.query):
                        _uid_ps = self.create_msg_returning_id_fn(sid_target, "user", self.query)
                        if _uid_ps > 0:
                            self.user_msg_ids[sid_target] = _uid_ps
                    self.persisted_user_sessions.add(sid_target)
                    self.user_saved_to_db = True
                if self.continue_last:
                    base_rec = self.continue_base_records.get(sid_target)
                    if base_rec:
                        merged_body = self.merge_continuation_fn(base_rec[1], final_reply)
                        updated_ok = self.update_msg_by_id_fn(base_rec[0], sid_target, merged_body)
                    else:
                        updated_ok = self.update_last_assistant_fn(sid_target, final_reply)
                    if not updated_ok:
                        _aid_cont = self.create_msg_returning_id_fn(
                            sid_target, "assistant", final_reply
                        )
                        if _aid_cont > 0:
                            self.draft_msg_ids[sid_target] = _aid_cont
                    self.assistant_saved_in_turn = True
                else:
                    draft_id = self.draft_msg_ids.get(sid_target)
                    if draft_id:
                        if not self.update_msg_by_id_fn(draft_id, sid_target, final_reply.strip()):
                            self.draft_msg_ids[sid_target] = self.create_msg_returning_id_fn(
                                sid_target, "assistant", final_reply.strip()
                            )
                    else:
                        self.draft_msg_ids[sid_target] = self.create_msg_returning_id_fn(
                            sid_target, "assistant", final_reply.strip()
                        )
                    self.assistant_saved_in_turn = True
                try:
                    refreshed_hist = self.get_chat_history_fn(sid_target, limit=200)
                    self.update_session_memory_structured_fn(sid_target, refreshed_hist)
                except Exception:
                    pass
            except Exception as db_exc:
                self.last_persist_error = self.format_error_fn(db_exc)

    def resolve_done_db_ids(
        self,
        effective_final_sid: str,
        *,
        get_latest_ids_fn: Callable[[str], Dict[str, Any]],
    ) -> Tuple[Optional[int], Optional[int]]:
        done_user_db_id: Optional[int] = None
        done_assistant_db_id: Optional[int] = None
        if self.is_ephemeral_session:
            return None, None
        if not self.continue_last:
            done_user_db_id = self.user_msg_ids.get(effective_final_sid)
        if (
            self.assistant_saved_in_turn
            or self.draft_msg_ids.get(effective_final_sid)
            or self.continue_base_records.get(effective_final_sid)
        ):
            if self.continue_last and effective_final_sid in self.continue_base_records:
                done_assistant_db_id = int(self.continue_base_records[effective_final_sid][0])
            elif effective_final_sid in self.draft_msg_ids:
                done_assistant_db_id = int(self.draft_msg_ids[effective_final_sid])
        if (done_user_db_id is None and not self.continue_last) or (
            done_assistant_db_id is None and self.assistant_saved_in_turn
        ):
            try:
                latest_ids = get_latest_ids_fn(effective_final_sid)
                if done_user_db_id is None and not self.continue_last:
                    done_user_db_id = latest_ids.get("user_db_id")
                if done_assistant_db_id is None and self.assistant_saved_in_turn:
                    done_assistant_db_id = latest_ids.get("assistant_db_id")
            except Exception:
                pass
        return done_user_db_id, done_assistant_db_id


@dataclass
class StreamPhaseState:
    first_token_ts: Optional[float] = None
    finish_reason: str = "stop"
    completion_tokens: int = 0
    max_new_tokens: int = 0
    last_phase_finish_reason: str = "stop"


def run_stream_phase_loop(
    *,
    state: StreamPhaseState,
    phase_prompt: str,
    phase_max_tokens: int,
    phase_temp: float,
    phase_repeat: float,
    phase_stops: List[str],
    strip_think_tags: bool,
    in_think_phase: bool,
    llm: Any,
    runtime: Any,
    session_id: str,
    my_session_req_id: int,
    my_stop_epoch: int,
    t_start: float,
    accumulated_text: List[str],
    raw_accumulated_text: List[str],
    raw_debug_chunks: Optional[List[str]] = None,
    chat_run_mode: Optional[str],
    chat_run_mode_max_think_tokens: Dict[str, int],
    max_think_tokens: int,
    gen_top_p: float,
    gen_min_p: float,
    gen_top_k: int,
    repeat_last_n: int,
    gen_presence: float,
    gen_frequency: float,
    cancel_criteria: Any,
    keepalive_poll_sec: float,
    requested_code_target: str,
    has_active_proj: bool,
    has_live_workspace: bool,
    is_webapp_req: bool,
    is_workspace_continue: bool,
    route_mode: str,
    continue_last: bool,
    is_davom_et_msg: bool,
    ui_run_mode: str,
    tag_filter_cls: Any,
    workspace_tracker_cls: Any,
    eval_cancelled_exc: type[BaseException],
    create_completion_safe_fn: Callable[..., Any],
    sanitize_uzbek_stream_token_fn: Callable[[str], str],
    has_repetition_loop_window_fn: Callable[..., bool],
    is_llama_decode_error_fn: Callable[[BaseException], bool],
    recover_llm_kv_fn: Callable[[Any], Any],
    enrich_sse_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    make_status_stage_fn: Callable[..., str],
    flush_assistant_draft_fn: Callable[..., None],
) -> Generator[str, None, None]:
    """Bitta generatsiya bosqichini (`think` yoki `answer`) xavfsiz SSE oqimida bajaradi."""
    word_buf: List[str] = []
    word_buf_len = 0
    last_flush_ts = time.perf_counter()
    last_sse_emit_ts = time.perf_counter()
    phase_accum: List[str] = []
    phase_reason = "stop"
    first_chunk_sent = False
    emitted_generating_stage = False
    newline_ticks = 0
    think_tokens_est = 0
    mode_think_cap = (
        chat_run_mode_max_think_tokens[chat_run_mode]
        if chat_run_mode is not None
        else max_think_tokens
    )
    _raw_think_limit = min(phase_max_tokens, mode_think_cap)
    think_soft_limit = (
        max(32, _raw_think_limit - 24)
        if (in_think_phase and _raw_think_limit >= 64)
        else (_raw_think_limit if in_think_phase else 0)
    )
    stream_tag_filter = tag_filter_cls(strip_think=strip_think_tags)

    has_active_workspace_target_stream = bool(
        requested_code_target == "workspace" or has_active_proj or has_live_workspace
    )
    can_track_workspace_file_tags = bool(
        has_active_workspace_target_stream
        or is_webapp_req
        or is_workspace_continue
        or route_mode == "workspace_edit"
    )
    is_read_only_stream_turn = (
        route_mode == "workspace_read"
        and not is_workspace_continue
        and not continue_last
        and not is_davom_et_msg
    )
    should_track_live_fences = bool(
        can_track_workspace_file_tags
        and not is_read_only_stream_turn
        and requested_code_target == "workspace"
    )
    ws_live_tracker = workspace_tracker_cls(
        enabled=bool(can_track_workspace_file_tags and not in_think_phase and not is_read_only_stream_turn),
        track_fences=should_track_live_fences,
        ui_run_mode=ui_run_mode,
        min_emit_interval_sec=0.055,
        step_interval_sec=0.4,
    )

    def _flush_buf() -> Optional[str]:
        nonlocal word_buf, word_buf_len, last_flush_ts
        if not word_buf:
            return None
        out_s = "".join(word_buf)
        word_buf = []
        word_buf_len = 0
        last_flush_ts = time.perf_counter()
        return out_s if out_s else None

    raw_phase_accum: List[str] = []
    attempt_prompt = phase_prompt
    attempt_max_tokens = phase_max_tokens
    state.max_new_tokens = int(phase_max_tokens or 0)

    for _attempt in range(2):
        stream = None
        try:
            stream = create_completion_safe_fn(
                llm,
                prompt=attempt_prompt,
                max_tokens=attempt_max_tokens,
                stream=True,
                temperature=phase_temp,
                top_p=gen_top_p,
                min_p=gen_min_p,
                top_k=gen_top_k,
                repeat_penalty=phase_repeat,
                repeat_last_n=repeat_last_n,
                presence_penalty=0.0 if in_think_phase else gen_presence,
                frequency_penalty=0.0 if in_think_phase else gen_frequency,
                stop=phase_stops,
                stopping_criteria=cancel_criteria,
            )
            for chunk in stream:
                if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                    phase_reason = "cancelled"
                    state.finish_reason = "cancelled"
                    break

                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                content = delta.get("content", "") if delta else choices[0].get("text", "")
                if choices[0].get("finish_reason"):
                    phase_reason = choices[0].get("finish_reason")
                    state.finish_reason = phase_reason
                    state.last_phase_finish_reason = phase_reason
                if not content:
                    continue

                if state.first_token_ts is None:
                    state.first_token_ts = time.time()
                    print(f"[Stream] First token yielded in {state.first_token_ts - t_start:.2f}s", flush=True)

                state.completion_tokens += 1
                if raw_debug_chunks is not None:
                    raw_debug_chunks.append(content)
                clean_token = sanitize_uzbek_stream_token_fn(content)
                if not clean_token:
                    continue
                raw_phase_accum.append(clean_token)

                now_loop = time.perf_counter()
                if (now_loop - last_sse_emit_ts) >= keepalive_poll_sec:
                    last_sse_emit_ts = now_loop
                    yield ": keepalive\n\n"

                if not in_think_phase:
                    raw_accumulated_text.append(clean_token)
                    if can_track_workspace_file_tags:
                        for ft_ev in ws_live_tracker.feed(clean_token):
                            last_sse_emit_ts = time.perf_counter()
                            if ft_ev.get("type") == "status_stage":
                                yield f"data: {json.dumps(ft_ev, ensure_ascii=False)}\n\n"
                                if ft_ev.get("stage") == "generating":
                                    emitted_generating_stage = True
                            else:
                                yield f"data: {json.dumps(enrich_sse_fn(ft_ev))}\n\n"
                    clean_token = stream_tag_filter.feed(clean_token)
                    if not clean_token:
                        continue
                    if not emitted_generating_stage and (not can_track_workspace_file_tags or ws_live_tracker.mode is None):
                        emitted_generating_stage = True
                        yield make_status_stage_fn("generating", detail="Javob yozilmoqda...")

                accumulated_text.append(clean_token)
                phase_accum.append(clean_token)
                word_buf.append(clean_token)
                word_buf_len += len(clean_token)

                now_ts = time.perf_counter()
                has_boundary = (
                    not first_chunk_sent
                    or "\n" in clean_token
                    or clean_token.endswith((" ", "\t", ".", ",", "!", "?", ";", ":", "`"))
                    or word_buf_len >= 4
                    or (now_ts - last_flush_ts) >= 0.045
                )
                if has_boundary:
                    flushed = _flush_buf()
                    if flushed:
                        first_chunk_sent = True
                        last_sse_emit_ts = time.perf_counter()
                        yield f"data: {json.dumps({'type': 'token', 'text': flushed})}\n\n"
                        flush_assistant_draft_fn(force=False)

                if in_think_phase:
                    think_tokens_est += 1
                    if think_tokens_est >= think_soft_limit:
                        think_grace_hard = min(phase_max_tokens, think_soft_limit + 24)
                        has_sentence_end = "\n" in clean_token or clean_token.endswith((".", "!", "?"))
                        has_word_end = clean_token.endswith((" ", "\t", ",", ";", ":"))
                        if (
                            has_sentence_end
                            or (has_word_end and think_tokens_est >= think_soft_limit + 16)
                            or think_tokens_est >= think_grace_hard
                        ):
                            phase_reason = "think_cap"
                            state.finish_reason = "stop"
                            break

                if "\n" in clean_token:
                    newline_ticks += 1
                    if newline_ticks >= 4 and (newline_ticks % 2 == 0):
                        if has_repetition_loop_window_fn(phase_accum, in_think_phase=in_think_phase):
                            phase_reason = "stop"
                            state.finish_reason = "stop"
                            break
            break
        except eval_cancelled_exc:
            phase_reason = "cancelled"
            state.finish_reason = "cancelled"
            break
        except Exception as stream_exc:
            if (
                _attempt == 0
                and is_llama_decode_error_fn(stream_exc)
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
            ):
                print(
                    f"[Stream][AutoRecovery] {stream_exc} — KV-kesh tozalanib Prompt Lookup o'chirildi, qayta urinilmoqda (1/1).",
                    flush=True,
                )
                recover_llm_kv_fn(llm)
                if raw_phase_accum:
                    already_raw = "".join(raw_phase_accum)
                    attempt_prompt = phase_prompt + already_raw
                    consumed_est = max(1, len(already_raw) // 3)
                    attempt_max_tokens = max(64, phase_max_tokens - consumed_est)
                continue
            raise
        finally:
            close_fn = getattr(stream, "close", None) if stream is not None else None
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            if hasattr(llm, "_requires_eval"):
                llm._requires_eval = True
            if phase_reason == "cancelled" and hasattr(llm, "reset"):
                try:
                    llm.reset()
                except Exception:
                    runtime.pending_kv_reset = True

    if not in_think_phase:
        for tail_ev in ws_live_tracker.flush():
            if tail_ev.get("type") == "live_file_update":
                yield f"data: {json.dumps(tail_ev)}\n\n"
            else:
                yield f"data: {json.dumps(enrich_sse_fn(tail_ev))}\n\n"
        rem_tag = stream_tag_filter.flush()
        if rem_tag:
            accumulated_text.append(rem_tag)
            word_buf.append(rem_tag)

    rem_chunk = _flush_buf()
    if rem_chunk:
        yield f"data: {json.dumps({'type': 'token', 'text': rem_chunk})}\n\n"
    flush_assistant_draft_fn(force=False)
