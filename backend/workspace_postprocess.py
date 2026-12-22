"""
Workspace post-processing, fail-closed pre-edit snapshot protection,
1-shot targeted SEARCH/REPLACE self-repair, and Ground-Truth verification.

Extracted cleanly from ``backend/app.py`` so workspace persistence and
verification can be unit-tested in isolation without Booting LlamaCpp/FastAPI.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple


_SOURCE_EXTRACT_MARKERS: Tuple[str, ...] = (
    "<file ",
    "<file\n",
    "<tool ",
    "<tool_call>",
    "<<<<<<< search",
    "<search>",
    "```patch:",
    "```diff:",
)

_READONLY_WRITE_TOKENS: Tuple[str, ...] = (
    "<file ",
    "<file\n",
    "write_or_patch_file",
    "write_file",
    "delete_file",
    "delete_folder",
)


@dataclass
class WorkspacePostprocessResult:
    mutable_active_proj: Optional[Dict[str, Any]]
    actual_mutated_paths: List[str] = field(default_factory=list)
    final_reply: str = ""
    was_cancelled_final: bool = False
    final_finish_reason: str = "stop"
    needs_reply_repersist: bool = False
    did_write_any_ws_change: bool = False
    ws_patch_report: Dict[str, Any] = field(default_factory=dict)


def select_source_reply_for_extract(final_reply: str, raw_full_reply: str) -> str:
    """
    Model javobidagi `<file>` / `<tool>` / `<<<<<<< SEARCH` markerlari stream filtrida
    tozalangan bo'lsa ham fayl ajratib olish uchun `raw_full_reply` dan foydalanadi.
    """
    raw_low = (raw_full_reply or "").lower()
    if any(tok in raw_low for tok in _SOURCE_EXTRACT_MARKERS):
        return raw_full_reply
    return final_reply


def has_readonly_write_attempt(source_text: str) -> bool:
    low = (source_text or "").lower()
    return any(tok in low for tok in _READONLY_WRITE_TOKENS)


def format_failed_patch_message(remaining_failed_patches: List[Dict[str, Any]]) -> Tuple[str, str]:
    failed_names = ", ".join(
        dict.fromkeys(str(fp.get("file") or "fayl") for fp in remaining_failed_patches)
    )
    failed_reasons = {str(fp.get("reason") or "") for fp in remaining_failed_patches}
    if "snapshot_failed" in failed_reasons:
        patch_err_msg = (
            "Saqlanmagan ish muhiti holatini himoya snapshoti sifatida saqlab bo'lmagani uchun "
            "fayl yangilash bekor qilindi."
        )
    elif "ambiguous_search" in failed_reasons:
        patch_err_msg = (
            f"{failed_names} faylida SEARCH bloki bir nechta joyga mos keldi (noaniq) va xavfsizlik uchun rad etildi."
        )
    elif "full_overwrite_blocked" in failed_reasons:
        patch_err_msg = (
            f"{failed_names} mavjud katta fayl himoyalangan: to'liq qayta yozish bloklandi (SEARCH/REPLACE kerak)."
        )
    elif "incomplete_generation_overwrite_blocked" in failed_reasons:
        patch_err_msg = (
            f"Generatsiya to'liq yakunlanmagani sababli {failed_names} faylini almashtirish bloklandi."
        )
    else:
        patch_err_msg = (
            f"{failed_names} fayliga kichik tahrir (SEARCH/REPLACE) mos kelmadi."
        )
    return failed_names, patch_err_msg


def build_targeted_repair_prompt(
    *,
    query_for_model: str,
    failed_patch_items: List[Dict[str, Any]],
    blocking_post_errors: List[Dict[str, Any]],
    current_ws_files_now: Dict[str, str],
) -> str:
    repair_ctx_parts: List[str] = []
    target_repair_files: List[str] = []
    if failed_patch_items:
        repair_ctx_parts.append("Quyidagi SEARCH/REPLACE tahrir(lar) faylga mos kelmadi:")
        for fp_item in failed_patch_items[:3]:
            fp_name = str(fp_item.get("file") or "")
            if fp_name and fp_name not in target_repair_files:
                target_repair_files.append(fp_name)
            fp_detail = f" — {fp_item['detail']}" if fp_item.get("detail") else ""
            repair_ctx_parts.append(
                f"- {fp_name} ({fp_item.get('reason', 'mismatch')}{fp_detail}):\n{fp_item.get('snippet', '')}"
            )
    if blocking_post_errors:
        repair_ctx_parts.append("Tekshiruv xatolari:")
        for b_err in blocking_post_errors[:4]:
            b_fn = str(b_err.get("file") or "")
            b_ln = int(b_err.get("line") or 1)
            if b_fn and b_fn not in target_repair_files:
                target_repair_files.append(b_fn)
            repair_ctx_parts.append(f"- {b_fn}:{b_ln} — {b_err.get('message', '')}")
    for r_fn in target_repair_files[:3]:
        r_src = current_ws_files_now.get(r_fn) or ""
        if not r_src.strip():
            continue
        r_lines = r_src.splitlines()
        if len(r_lines) <= 95:
            numbered = "\n".join(f"{idx}: {ln}" for idx, ln in enumerate(r_lines, start=1))
            repair_ctx_parts.append(f"Mavjud `{r_fn}` (to'liq, {len(r_lines)} qator):\n```\n{numbered}\n```")
        else:
            err_lns = [int(d.get("line") or 1) for d in blocking_post_errors if d.get("file") == r_fn]
            snippet_lines: List[str] = []
            used_idx: set[int] = set()
            for center_ln in (err_lns[:3] or [max(1, len(r_lines) // 2)]):
                for idx_r in range(max(1, center_ln - 15), min(len(r_lines), center_ln + 15) + 1):
                    if idx_r not in used_idx:
                        used_idx.add(idx_r)
                        snippet_lines.append(f"{idx_r}: {r_lines[idx_r - 1]}")
            repair_ctx_parts.append(f"Mavjud `{r_fn}` kerakli qatorlari:\n```\n" + "\n".join(snippet_lines) + "\n```")
    return (
        f"Foydalanuvchi so'rovi: {query_for_model[:240]}\n\n"
        + "\n\n".join(repair_ctx_parts)
        + "\n\nFaqat yuqoridagi xato yoki mos kelmagan tahrirni tuzatib, to'g'ri `<file path=\"...\">` "
        "(mavjud katta faylda yagona aniq `<<<<<<< SEARCH\\n...\\n=======\\n...\\n>>>>>>> REPLACE`, kichik faylda to'liq kod) ko'rinishida yoz."
    )


def run_workspace_postprocessing(
    *,
    accumulated_text: List[str],
    raw_accumulated_text: List[str],
    last_assistant_turn: str,
    req_continue_last: bool,
    req_workspace_files: Optional[Dict[str, str]],
    req_project_title: Optional[str],
    query_for_model: str,
    effective_sys_prompt: str,
    route_mode: str,
    ran_phase3_tool_loop: bool,
    was_cancelled_final: bool,
    final_finish_reason: str,
    main_finish_reason: Optional[str],
    is_ephemeral_session: bool,
    mutable_active_proj: Optional[Dict[str, Any]],
    has_live_workspace: bool,
    is_workspace_continue: bool,
    is_davom_et_msg: bool,
    is_short_snippet_req: bool,
    is_standalone_js_problem: bool,
    is_staged_req: bool,
    is_webapp_req: bool,
    is_project_code_task: bool,
    requested_code_target: str,
    effective_workspace_active: bool,
    actual_mutated_paths: List[str],
    chat_run_mode: str,
    llm: Any,
    runtime: Any,
    session_id: str,
    my_session_req_id: str,
    my_stop_epoch: int,
    safe_project_ext_pattern: str,
    model_ctx_size: int,
    qwen3_no_think_prefix: str,
    gen_code_repeat_penalty: float,
    gen_repeat_last_n: int,
    llama_eval_cancelled_exc: type,
    stopping_criteria_list_cls: Any,
    merge_continuation_text_fn: Callable[[str, str], str],
    enrich_sse_event_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    create_manual_snapshot_fn: Callable[..., Optional[Dict[str, Any]]],
    user_requested_full_rewrite_fn: Callable[[str], bool],
    extract_project_files_fn: Callable[..., Dict[str, str]],
    extract_plan_fn: Callable[[str], str],
    merge_project_decision_memory_fn: Callable[[str, str], str],
    save_project_fn: Callable[..., Dict[str, Any]],
    derive_auto_project_title_fn: Callable[[], str],
    sync_session_chat_and_memory_fn: Callable[[str, str], Any],
    enforce_4096_context_budget_fn: Callable[..., Dict[str, Any]],
    make_raw_chatml_fn: Callable[[List[Dict[str, str]], str], str],
    create_completion_safe_fn: Callable[..., Any],
    claims_unapplied_code_fix_fn: Callable[[str], bool],
) -> Generator[str, None, WorkspacePostprocessResult]:
    """
    Javob generatsiyasi tugagandan so'ng workspace fayllarini ajratish, pre-edit himoya snapshoti,
    1-martalik SEARCH/REPLACE auto-repair, SSE holat xabarlari va Ground-Truth tekshiruvini bajaradi.
    """
    final_reply = (
        merge_continuation_text_fn(last_assistant_turn, "".join(accumulated_text))
        if (req_continue_last and last_assistant_turn)
        else "".join(accumulated_text)
    )
    raw_full_reply = (
        merge_continuation_text_fn(last_assistant_turn, "".join(raw_accumulated_text))
        if (req_continue_last and last_assistant_turn and raw_accumulated_text)
        else ("".join(raw_accumulated_text) if raw_accumulated_text else final_reply)
    )
    source_reply_for_extract = select_source_reply_for_extract(final_reply, raw_full_reply)

    is_read_only_workspace_turn = (
        ran_phase3_tool_loop
        or (
            route_mode == "workspace_read"
            and not is_workspace_continue
            and not req_continue_last
            and not is_davom_et_msg
        )
    )
    if (
        is_read_only_workspace_turn
        and not ran_phase3_tool_loop
        and not was_cancelled_final
        and source_reply_for_extract.strip()
        and has_readonly_write_attempt(source_reply_for_extract)
    ):
        _ro_err_payload = enrich_sse_event_fn({
            "type": "agent_step",
            "step": 1,
            "tool": "write_or_patch_file",
            "args_preview": "read-only blok",
            "status": "error",
            "ok": False,
            "output": "workspace_read rejimida fayl yozish/o'chirish bloklandi.",
        })
        yield f"data: {json.dumps(_ro_err_payload)}\n\n"

    needs_reply_repersist = False
    ws_patch_report: Dict[str, Any] = {}
    did_write_any_ws_change = False
    has_active_workspace_target = bool(mutable_active_proj is not None or has_live_workspace)
    base_existing_files_for_gt: Dict[str, str] = dict(
        (mutable_active_proj.get("files") if mutable_active_proj else None) or {}
    )
    if req_workspace_files:
        for k, v in req_workspace_files.items():
            if isinstance(v, str) and v.strip():
                base_existing_files_for_gt[k] = v

    if (
        not was_cancelled_final
        and source_reply_for_extract.strip()
        and not is_ephemeral_session
        and not is_read_only_workspace_turn
    ):
        src_low = source_reply_for_extract.lower()
        is_error_only_reply = bool(
            "[error:" in src_low
            and "<file " not in src_low
            and "<tool " not in src_low
            and "<tool_call>" not in src_low
        )
        has_model_file_directive = bool(
            not is_error_only_reply
            and (
                "<file " in src_low
                or "<file\n" in src_low
                or "<tool " in src_low
                or "<tool_call>" in src_low
                or re.search(
                    r"```(?:patch|diff)\s*[:\s]\s*[a-zA-Z0-9_\-\./]+\.(?:"
                    + safe_project_ext_pattern
                    + r")",
                    source_reply_for_extract,
                    re.IGNORECASE,
                )
            )
        )
        has_named_code_fence = bool(
            not is_error_only_reply
            and re.search(
                r"```(?:(?:html|css|scss|javascript|js|mjs|cjs|ts|tsx|jsx|typescript|json|py|python|md|sql|csv|yaml|yml|toml|xml|svg|sh|graphql|patch|diff)\s*[:\s]\s*)?[a-zA-Z0-9_\-\./]+\.(?:"
                + safe_project_ext_pattern
                + r")",
                source_reply_for_extract,
                re.IGNORECASE,
            )
        )
        can_auto_extract_in_general_chat = bool(
            not is_error_only_reply
            and not has_active_workspace_target
            and not is_short_snippet_req
            and not is_standalone_js_problem
            and not is_staged_req
            and requested_code_target == "workspace"
            and (has_model_file_directive or has_named_code_fence)
        )
        explicit_workspace_write_turn = bool(
            not is_error_only_reply
            and has_active_workspace_target
            and requested_code_target == "workspace"
            and (has_named_code_fence or is_workspace_continue)
            and not is_short_snippet_req
            and not is_standalone_js_problem
        )
        if (
            (has_active_workspace_target and has_model_file_directive)
            or explicit_workspace_write_turn
            or can_auto_extract_in_general_chat
        ):
            base_existing_files = dict(base_existing_files_for_gt)
            unsaved_snapshot_saved_files: Optional[Dict[str, str]] = None
            snapshot_aborted_save = False

            def _ensure_unsaved_editor_snapshot(
                proj_obj: Optional[Dict[str, Any]],
                editor_files: Dict[str, str],
            ) -> Tuple[bool, Optional[str]]:
                """
                Agar editor holati (`req_workspace_files`) DB holatidan farq qilsa, saqlashdan oldin
                saqlanmagan editor kodini snapshot qiladi. Bir xil holatni takror snapshot qilmaydi;
                snapshot muvaffaqiyatsiz bo'lsa saqlashni to'xtatadi (fail-closed).
                """
                nonlocal unsaved_snapshot_saved_files
                if not proj_obj or not proj_obj.get("id") or not editor_files:
                    return True, None
                db_files_now = proj_obj.get("files") or {}
                if editor_files == db_files_now:
                    return True, None
                if unsaved_snapshot_saved_files is not None and unsaved_snapshot_saved_files == editor_files:
                    return True, None
                try:
                    snap_res = create_manual_snapshot_fn(
                        int(proj_obj["id"]),
                        dict(editor_files),
                        label="Tahrirdan oldingi ish muhiti",
                    )
                    if not snap_res or not snap_res.get("id"):
                        return False, "Tahrirdan oldingi ish muhiti snapshotini yaratib bo'lmadi."
                    unsaved_snapshot_saved_files = dict(editor_files)
                    return True, None
                except Exception as snap_exc:
                    print(f"[PreEditSnapshot][AbortSave] {snap_exc}", flush=True)
                    return False, f"Tahrirdan oldingi ish muhiti snapshotini saqlashda xato: {snap_exc}"

            resolved_title_for_repair = (
                (mutable_active_proj["title"] if mutable_active_proj else None)
                or ((req_project_title or "").strip() if (req_project_title or "").strip() and req_project_title != "Yangi Loyiha" else None)
                or "Web Loyiha"
            )
            is_incomplete_gen = bool(
                was_cancelled_final
                or final_finish_reason in ("length", "soft_limit", "error", "busy")
                or main_finish_reason == "length"
            )
            user_allows_full_rewrite = user_requested_full_rewrite_fn(query_for_model)
            extracted_files = extract_project_files_fn(
                source_reply_for_extract,
                base_existing_files if base_existing_files else None,
                require_html_for_new_project=(not has_active_workspace_target),
                allow_general_js_for_active_project=has_active_workspace_target,
                project_title=resolved_title_for_repair,
                patch_report=ws_patch_report,
                is_incomplete_generation=is_incomplete_gen,
                allow_large_overwrite=user_allows_full_rewrite,
            )
            extracted_plan = extract_plan_fn(source_reply_for_extract)
            updated_proj = None
            if extracted_files:
                changed_keys = sorted(
                    k for k in (set(extracted_files.keys()) | set(base_existing_files.keys()))
                    if extracted_files.get(k) != base_existing_files.get(k)
                )
                did_write_any_ws_change = bool(changed_keys)
                yield f"data: {json.dumps(enrich_sse_event_fn({'type': 'phase', 'phase': 'verifying'}))}\n\n"
                if mutable_active_proj:
                    snap_ok = True
                    snap_err: Optional[str] = None
                    if did_write_any_ws_change:
                        snap_ok, snap_err = _ensure_unsaved_editor_snapshot(
                            mutable_active_proj,
                            base_existing_files,
                        )
                    if not snap_ok:
                        snapshot_aborted_save = True
                        did_write_any_ws_change = False
                        ws_patch_report.setdefault("failed_patches", []).append({
                            "file": "workspace",
                            "reason": "snapshot_failed",
                            "detail": snap_err or "Pre-edit snapshot yaratib bo'lmadi.",
                        })
                    else:
                        prev_plan = mutable_active_proj.get("plan_markdown") or ""
                        merged_decision = merge_project_decision_memory_fn(prev_plan, query_for_model)
                        final_plan = extracted_plan or merged_decision or prev_plan
                        updated_proj = save_project_fn(
                            title=mutable_active_proj["title"],
                            category=mutable_active_proj.get("category", "web_app"),
                            proj_id=mutable_active_proj["id"],
                            files=extracted_files,
                            plan_markdown=final_plan,
                            session_id=session_id,
                        )
                        actual_mutated_paths = changed_keys
                else:
                    auto_title = derive_auto_project_title_fn()
                    init_decision = extracted_plan or merge_project_decision_memory_fn("", query_for_model) or ""
                    updated_proj = save_project_fn(
                        title=auto_title,
                        category="web_app",
                        files=extracted_files,
                        plan_markdown=init_decision,
                        session_id=session_id,
                    )
                    actual_mutated_paths = sorted(str(k) for k in extracted_files.keys())
                    if updated_proj and updated_proj.get("id") and not is_ephemeral_session:
                        new_proj_sid = f"project_{updated_proj['id']}"
                        if new_proj_sid != session_id:
                            try:
                                sync_session_chat_and_memory_fn(session_id, new_proj_sid)
                            except Exception:
                                pass
                if updated_proj is not None:
                    mutable_active_proj = updated_proj

            # 1 martalik maqsadli loyiha tuzatish (failed SEARCH/REPLACE patch yoki saqlangandan keyingi blocking xato bo'lsa)
            current_ws_files_now = dict((updated_proj.get("files") if updated_proj else None) or base_existing_files)
            post_ver_diags = list((((updated_proj or {}).get("verification") or {}).get("diagnostics")) or [])
            blocking_post_errors = [
                d for d in post_ver_diags
                if isinstance(d, dict) and d.get("severity") == "error"
            ]
            failed_patch_items = list(ws_patch_report.get("failed_patches") or [])
            should_try_targeted_ws_repair = bool(
                not was_cancelled_final
                and not is_incomplete_gen
                and not snapshot_aborted_save
                and chat_run_mode != "fast"
                and llm is not None
                and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                and current_ws_files_now
                and (
                    failed_patch_items
                    or (route_mode == "workspace_edit" and blocking_post_errors)
                )
            )
            if should_try_targeted_ws_repair:
                repair_user_prompt = build_targeted_repair_prompt(
                    query_for_model=query_for_model,
                    failed_patch_items=failed_patch_items,
                    blocking_post_errors=blocking_post_errors,
                    current_ws_files_now=current_ws_files_now,
                )
                repair_msgs = [
                    {"role": "system", "content": effective_sys_prompt},
                    {"role": "user", "content": repair_user_prompt},
                ]
                repair_b_info = enforce_4096_context_budget_fn(
                    repair_msgs,
                    count_tokens_fn=runtime.count_prompt_tokens,
                    ctx_size=model_ctx_size,
                    min_gen_reserve_tokens=512,
                    max_active_history=2,
                    current_query=query_for_model,
                    is_project_linked=True,
                )
                ws_repair_raw_prompt = make_raw_chatml_fn(repair_b_info["messages"], qwen3_no_think_prefix)
                rep_toks = runtime.count_prompt_tokens(ws_repair_raw_prompt) + 24
                rep_budget = min(1024, max(128, model_ctx_size - rep_toks - 8))
                rep_chunks: List[str] = []
                rep_cancelled = False
                rep_lock_timed_out = False
                rep_inference_started = False
                rep_failed_with_exc = False
                rep_finish_reason = "stop"
                if rep_budget >= 128:
                    rep_lock_acquired = False
                    try:
                        # Lock kutish chegaralangan (<= 2.5s) va yangi so'rovlarni preempt qilmaydi
                        rep_deadline = time.monotonic() + 2.5
                        if runtime.inference_lock.acquire(blocking=False):
                            rep_lock_acquired = True
                        else:
                            while time.monotonic() < rep_deadline:
                                if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                                    rep_cancelled = True
                                    break
                                remaining_wait = rep_deadline - time.monotonic()
                                if remaining_wait <= 0:
                                    break
                                if runtime.inference_lock.acquire(timeout=min(0.1, remaining_wait)):
                                    rep_lock_acquired = True
                                    break

                        if not rep_lock_acquired and not rep_cancelled:
                            rep_lock_timed_out = True
                            rep_finish_reason = "busy"
                        elif rep_lock_acquired:
                            if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                                rep_cancelled = True
                            else:
                                runtime.set_lock_holder(session_id, my_session_req_id, my_stop_epoch)
                                if runtime.pending_kv_reset and llm is not None:
                                    try:
                                        if hasattr(llm, "reset"):
                                            llm.reset()
                                        runtime.cache_dirty = False
                                        runtime.pending_kv_reset = False
                                    except Exception:
                                        runtime.cache_dirty = True
                                        runtime.pending_kv_reset = True
                                rep_cancel_criteria = stopping_criteria_list_cls(
                                    [lambda _ids, _logits: runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)]
                                )
                                rep_inference_started = True
                                rep_stream = create_completion_safe_fn(
                                    llm,
                                    prompt=ws_repair_raw_prompt,
                                    max_tokens=rep_budget,
                                    stream=True,
                                    temperature=0.15,
                                    top_p=0.9,
                                    repeat_penalty=gen_code_repeat_penalty,
                                    repeat_last_n=gen_repeat_last_n,
                                    stop=["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
                                    stopping_criteria=rep_cancel_criteria,
                                )
                                for r_chk in rep_stream:
                                    if runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                                        rep_cancelled = True
                                        break
                                    r_ch = (r_chk.get("choices") or [{}])[0]
                                    if r_ch.get("finish_reason"):
                                        rep_finish_reason = str(r_ch.get("finish_reason"))
                                    r_d = (r_ch.get("delta") or {}).get("content") or r_ch.get("text") or ""
                                    if r_d:
                                        rep_chunks.append(str(r_d))
                    except llama_eval_cancelled_exc:
                        rep_cancelled = True
                    except Exception as rep_exc:
                        rep_failed_with_exc = True
                        rep_finish_reason = "error"
                        if rep_inference_started:
                            runtime.cache_dirty = True
                            runtime.pending_kv_reset = True
                        print(f"[WorkspaceRepair][NonFatal] {rep_exc}", flush=True)
                    finally:
                        if rep_lock_acquired:
                            runtime.clear_lock_holder()
                            needs_rep_kv_reset = bool(
                                runtime.pending_kv_reset
                                or rep_cancelled
                                or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                                or (rep_failed_with_exc and rep_inference_started)
                            )
                            if needs_rep_kv_reset and llm is not None:
                                try:
                                    if hasattr(llm, "reset"):
                                        llm.reset()
                                    runtime.cache_dirty = False
                                    runtime.pending_kv_reset = False
                                except Exception:
                                    runtime.cache_dirty = True
                                    runtime.pending_kv_reset = True
                            try:
                                runtime.inference_lock.release()
                            except RuntimeError:
                                pass
                if rep_cancelled or runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch):
                    was_cancelled_final = True
                    final_finish_reason = "cancelled"
                elif not rep_failed_with_exc and not rep_lock_timed_out:
                    rep_reply_str = "".join(rep_chunks).strip()
                    if rep_reply_str:
                        rep_patch_report: Dict[str, Any] = {}
                        rep_is_incomplete = bool(
                            rep_cancelled
                            or rep_finish_reason in ("length", "soft_limit", "error", "busy")
                        )
                        repaired_ws_files = extract_project_files_fn(
                            rep_reply_str,
                            current_ws_files_now,
                            require_html_for_new_project=False,
                            allow_general_js_for_active_project=True,
                            project_title=resolved_title_for_repair,
                            patch_report=rep_patch_report,
                            is_incomplete_generation=rep_is_incomplete,
                            allow_large_overwrite=user_allows_full_rewrite,
                        )
                        if (
                            not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
                            and repaired_ws_files
                            and any(
                                repaired_ws_files.get(k) != current_ws_files_now.get(k)
                                for k in (set(repaired_ws_files.keys()) | set(current_ws_files_now.keys()))
                            )
                        ):
                            rep_snap_ok = True
                            rep_snap_err: Optional[str] = None
                            if mutable_active_proj:
                                rep_snap_ok, rep_snap_err = _ensure_unsaved_editor_snapshot(
                                    mutable_active_proj,
                                    base_existing_files,
                                )
                            if not rep_snap_ok:
                                snapshot_aborted_save = True
                                ws_patch_report.setdefault("failed_patches", []).append({
                                    "file": "workspace",
                                    "reason": "snapshot_failed",
                                    "detail": rep_snap_err or "Pre-edit snapshot yaratib bo'lmadi.",
                                })
                            else:
                                did_write_any_ws_change = True
                                extracted_files = repaired_ws_files
                                if mutable_active_proj:
                                    updated_proj = save_project_fn(
                                        title=mutable_active_proj["title"],
                                        category=mutable_active_proj.get("category", "web_app"),
                                        proj_id=mutable_active_proj["id"],
                                        files=repaired_ws_files,
                                        plan_markdown=mutable_active_proj.get("plan_markdown") or "",
                                        session_id=session_id,
                                    )
                                else:
                                    updated_proj = save_project_fn(
                                        title=resolved_title_for_repair,
                                        category="web_app",
                                        files=repaired_ws_files,
                                        session_id=session_id,
                                    )
                                mutable_active_proj = updated_proj
                                actual_mutated_paths = sorted(
                                    k for k in (set(repaired_ws_files.keys()) | set(base_existing_files.keys()))
                                    if repaired_ws_files.get(k) != base_existing_files.get(k)
                                )
                                resolved_ok = set(rep_patch_report.get("applied_patches") or []) | {
                                    k for k in repaired_ws_files if repaired_ws_files.get(k) != current_ws_files_now.get(k)
                                }
                                ws_patch_report["failed_patches"] = [
                                    fp for fp in failed_patch_items if fp.get("file") not in resolved_ok
                                ]

            if updated_proj:
                if not final_reply.strip():
                    file_summary_items = [
                        f"{k} ({len(str(v).splitlines())} qator)"
                        for k, v in (updated_proj.get("files") or {}).items()
                        if str(v or "").strip()
                    ]
                    summary_notice = f"Loyiha fayllari Ish muhitiga saqlandi: {', '.join(file_summary_items)}."
                    yield f"data: {json.dumps({'type': 'workspace_notice', 'level': 'info', 'message': summary_notice}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'project_updated', 'project': updated_proj, 'verification': updated_proj.get('verification')})}\n\n"

            remaining_failed_patches = list(ws_patch_report.get("failed_patches") or [])
            if remaining_failed_patches and not was_cancelled_final:
                failed_names, patch_err_msg = format_failed_patch_message(remaining_failed_patches)
                patch_err_payload = enrich_sse_event_fn({
                    "type": "agent_step",
                    "step": 1,
                    "tool": "write_or_patch_file",
                    "args_preview": failed_names,
                    "status": "error",
                    "ui_status": "Error",
                    "ok": False,
                    "output": patch_err_msg,
                    "error_message": patch_err_msg,
                })
                yield f"data: {json.dumps(patch_err_payload)}\n\n"
                yield f"data: {json.dumps({'type': 'workspace_notice', 'level': 'warning', 'message': patch_err_msg}, ensure_ascii=False)}\n\n"

    # Ground-Truth Verification: Model 0 bayt yozib (yoki mavjud fayllarga hech narsa o'zgartirmay) "yaratildi / tuzatildi / saqlandi" deb yolg'on da'vo qilsa bloklash.
    is_gt_workspace_turn = bool(
        not is_read_only_workspace_turn
        and (
            effective_workspace_active
            or is_webapp_req
            or route_mode == "workspace_edit"
            or (is_project_code_task and requested_code_target != "chat")
            or is_workspace_continue
        )
    )
    if (
        not was_cancelled_final
        and not is_ephemeral_session
        and is_gt_workspace_turn
        and claims_unapplied_code_fix_fn(final_reply)
    ):
        current_proj_files = dict(((mutable_active_proj or {}).get("files") if mutable_active_proj else None) or {})
        if req_workspace_files:
            for k, v in req_workspace_files.items():
                if isinstance(v, str) and v.strip():
                    current_proj_files.setdefault(k, v)
        non_empty_written = {
            k: len(str(v).encode("utf-8"))
            for k, v in current_proj_files.items()
            if isinstance(v, str) and v.strip()
        }
        claimed_no_edit_on_existing = bool(
            has_active_workspace_target
            and base_existing_files_for_gt
            and not did_write_any_ws_change
            and not ws_patch_report.get("failed_patches")
        )
        if (len(non_empty_written) == 0 or claimed_no_edit_on_existing) and "ish muhitiga hech qanday" not in final_reply.lower():
            gt_msg = (
                "Mavjud loyiha fayllariga amalda o'zgarish qo'llanmadi."
                if claimed_no_edit_on_existing
                else "Ish muhitiga hech qanday fayl yozilmadi (0 bayt)."
            )
            err_step_payload = enrich_sse_event_fn({
                "type": "agent_step",
                "step": 1,
                "tool": "write_or_patch_file",
                "args_preview": "o'zgarish qo'llanmadi" if claimed_no_edit_on_existing else "0 bayt yozildi",
                "status": "error",
                "ui_status": "Error",
                "ok": False,
                "output": gt_msg,
                "error_message": gt_msg,
            })
            yield f"data: {json.dumps(err_step_payload)}\n\n"
            yield f"data: {json.dumps({'type': 'workspace_notice', 'level': 'warning', 'message': gt_msg}, ensure_ascii=False)}\n\n"

    return WorkspacePostprocessResult(
        mutable_active_proj=mutable_active_proj,
        actual_mutated_paths=actual_mutated_paths,
        final_reply=final_reply,
        was_cancelled_final=was_cancelled_final,
        final_finish_reason=final_finish_reason,
        needs_reply_repersist=needs_reply_repersist,
        did_write_any_ws_change=did_write_any_ws_change,
        ws_patch_report=ws_patch_report,
    )
