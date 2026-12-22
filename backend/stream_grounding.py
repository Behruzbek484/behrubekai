"""
Pre-generation Retrieval (Offline RAG + Live Web Search + Source Verification)
and Preflight Workspace / OCR Grounding Assembly.

Extracted cleanly from ``backend/app.py`` so grounding orchestration can be
unit-tested independently without booting LlamaCpp or FastAPI.
"""

from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple


@dataclass
class GroundingRetrievalResult:
    knowledge_lane: str
    is_live_news_lane: bool
    will_run_rag: bool
    context_grounding_parts: List[str] = field(default_factory=list)
    ephemeral_search_hits: List[Dict[str, str]] = field(default_factory=list)
    web_context_block: str = ""
    web_search_is_enabled: bool = True
    should_run_live_web: bool = False
    source_verification: Dict[str, Any] = field(default_factory=dict)
    dynamic_grounding_suffix: str = ""
    search_orchestrator: Any = None


@dataclass
class PreflightGroundingResult:
    dynamic_grounding_suffix: str
    term_ctx: str
    preflight_live_ws_map: Dict[str, str] = field(default_factory=dict)
    preview_err_list: List[str] = field(default_factory=list)


def run_grounding_retrieval_stage(
    *,
    route_decision: Any,
    turn_signals: Any,
    nlp: Dict[str, Any],
    query_for_model: str,
    effective_web_search_query: str,
    dynamic_grounding_suffix: str,
    combined_sources: List[Dict[str, Any]],
    active_runtime_settings: Dict[str, Any],
    req_use_rag: bool,
    req_ephemeral_search: bool,
    req_continue_last: bool,
    should_query_rag: bool,
    is_followup_search_req: bool,
    is_davom_et_msg: bool,
    is_tiny_greeting_early: bool,
    is_pure_coding_puzzle: bool,
    effective_workspace_active: bool,
    is_webapp_req: bool,
    is_host_repo_req_early: bool,
    is_memory_recall_query: bool,
    is_meta_self_q: bool,
    chat_run_mode: str,
    session_id: str,
    runtime: Any,
    my_session_req_id: str,
    my_stop_epoch: int,
    fast_rag_max_docs: int,
    fast_rag_max_chars: int,
    max_tech_rag_docs: int,
    max_rag_docs: int,
    max_tech_rag_chars: int,
    max_factual_rag_chars: int,
    max_rag_context_chars: int,
    default_web_timeout_sec: float,
    fast_web_timeout_sec: float,
    empty_web_search_web_context: str,
    trace_emitter: Any,
    enrich_sse_event_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    retrieve_hybrid_knowledge_fn: Callable[..., List[Dict[str, Any]]],
    filter_and_pack_rag_results_fn: Callable[..., Tuple[List[Dict[str, Any]], str]],
    plan_web_search_fn: Callable[..., Any],
    live_web_search_fn: Callable[..., Any],
    ephemeral_deep_web_search_fn: Callable[..., Any],
    verify_grounding_fn: Callable[..., Dict[str, Any]],
    format_web_context_block_fn: Callable[..., str],
    search_orchestrator_cls: Any,
    wikidata_provider: Any,
    default_wikidata_provider: Any,
    openalex_provider: Any,
    default_openalex_provider: Any,
    mdn_provider: Any,
    default_mdn_provider: Any,
    is_live_web_real: bool,
    get_session_topic_digests_fn: Callable[..., str],
    normalize_web_timeout_sec_fn: Callable[[Any], float],
    needs_wiki_tables_fn: Callable[[str], bool],
    needs_deep_wiki_sections_fn: Callable[[str], bool],
) -> Generator[str, None, GroundingRetrievalResult]:
    """
    Runs isolated offline RAG retrieval and live parallel web search orchestration,
    emitting SSE trace/status events and assembling `<context>` / `<web_context>`.
    """
    knowledge_lane = route_decision.knowledge_lane
    is_live_news_lane = knowledge_lane == "live_news" and not req_use_rag

    context_grounding_parts: List[str] = []
    rag_packed_block = ""
    searching_stage_opened = False
    will_run_rag = bool(
        should_query_rag
        and not is_live_news_lane
        and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
    )
    if will_run_rag:
        rag_trace_source = "tech_rag" if route_decision.rag_target == "tech" else "general_rag"
        effective_rag_query = (
            effective_web_search_query
            if (is_followup_search_req and effective_web_search_query)
            else query_for_model
        )
        searching_stage_opened = True
        yield trace_emitter.open_stage(
            "searching",
            label="Bilim bazasi qidirilmoqda",
            detail=effective_rag_query[:80],
            trigger_source="hybrid_rag",
        )
        yield f"data: {json.dumps(enrich_sse_event_fn({'type': 'phase', 'phase': 'searching'}))}\n\n"
        yield trace_emitter.status_stage("searching", detail="Bilim bazasi qidirilmoqda...")
        yield trace_emitter.trace_sse(
            "agent_retrieval_started",
            source=rag_trace_source,
            query=effective_rag_query[:120],
            skipped=False,
        )
        t_rag_start = time.perf_counter()
        try:
            is_tech_rag_route = route_decision.rag_target == "tech"
            is_fast_compact_rag = chat_run_mode == "fast" and not req_use_rag
            if is_fast_compact_rag:
                rag_top_k_req = fast_rag_max_docs
                rag_char_limit = fast_rag_max_chars
            else:
                rag_top_k_req = max_tech_rag_docs if is_tech_rag_route else max_rag_docs
                if is_tech_rag_route:
                    rag_char_limit = max_tech_rag_chars
                else:
                    rag_char_limit = (
                        max_factual_rag_chars
                        if (route_decision.mode == "knowledge_rag" and not req_use_rag)
                        else max_rag_context_chars
                    )
            hybrid_hits = retrieve_hybrid_knowledge_fn(
                effective_rag_query,
                use_rag_flag=req_use_rag,
                nlp=nlp,
                top_k=rag_top_k_req,
                workspace_files=None,
                route_mode=route_decision.mode,
                rag_target=route_decision.rag_target,
                tech_categories=route_decision.tech_categories,
            )
            if hybrid_hits:
                kept_hits, rag_packed_block = filter_and_pack_rag_results_fn(
                    hybrid_hits,
                    query=effective_rag_query,
                    max_docs=rag_top_k_req,
                    max_chars=rag_char_limit,
                )
                for hit in kept_hits:
                    combined_sources.append({
                        "title": hit["title"],
                        "category": hit["category"],
                        "source_ref": hit.get("source_ref", "Tasdiqlangan Oflayn Baza"),
                        "domain": hit.get("domain", "curated"),
                        "confidence": hit.get("confidence", 85),
                        "source": hit.get("source", "hybrid"),
                    })
                if rag_packed_block:
                    context_grounding_parts.append(rag_packed_block)
        except Exception as rag_exc:
            print(f"[RAG][NonFatal] {rag_exc}", flush=True)
        rag_dur_ms = max(0, int((time.perf_counter() - t_rag_start) * 1000))
        yield trace_emitter.trace_sse(
            "agent_retrieval_completed",
            source=rag_trace_source,
            hits_count=len(combined_sources),
            duration_ms=rag_dur_ms,
            skipped=False,
            top_titles=[str(s.get("title") or "")[:60] for s in combined_sources[:3]],
        )

    ephemeral_search_hits: List[Dict[str, str]] = []
    web_context_block: str = ""
    web_search_is_enabled = bool(active_runtime_settings.get("web_search_enabled", True))
    effective_ephemeral_search = bool(web_search_is_enabled and req_ephemeral_search)
    _cancelled_pre_web = runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
    web_plan = plan_web_search_fn(
        turn_signals,
        web_search_enabled=web_search_is_enabled,
        ephemeral_search_requested=bool(req_ephemeral_search),
        route_decision=route_decision,
        combined_sources=combined_sources,
        is_followup_search_req=is_followup_search_req,
        is_continue_last=bool(req_continue_last),
        is_davom_et_msg=is_davom_et_msg,
        is_tiny_greeting_early=is_tiny_greeting_early,
        is_pure_coding_puzzle=is_pure_coding_puzzle,
        effective_workspace_active=effective_workspace_active,
        is_webapp_req=is_webapp_req,
        is_host_repo_req=is_host_repo_req_early,
        explicit_use_rag=bool(req_use_rag),
        is_cancelled=_cancelled_pre_web,
        chat_run_mode=chat_run_mode,
    )
    should_run_live_web = bool(web_plan.should_run_live_web)

    if should_run_live_web and not searching_stage_opened:
        searching_stage_opened = True
        yield trace_emitter.open_stage(
            "searching",
            label="Jonli manbalar qidirilmoqda",
            detail=f"{effective_web_search_query[:64]} [{web_plan.reason}]",
            trigger_source="live_web_search",
        )
        yield f"data: {json.dumps(enrich_sse_event_fn({'type': 'phase', 'phase': 'searching'}))}\n\n"
    if combined_sources:
        yield f"data: {json.dumps({'type': 'fts_info', 'sources': len(combined_sources), 'hits': combined_sources})}\n\n"
        if not should_run_live_web:
            yield trace_emitter.status_stage("reading", detail=f"{len(combined_sources)} ta RAG manba")

    source_verification: Dict[str, Any] = {}
    active_extra_providers: List[Tuple[str, Any]] = []
    if is_live_web_real or wikidata_provider is not default_wikidata_provider:
        active_extra_providers.append(("wikidata", wikidata_provider))
    if is_live_web_real or openalex_provider is not default_openalex_provider:
        active_extra_providers.append(("openalex", openalex_provider))
    if is_live_web_real or mdn_provider is not default_mdn_provider:
        active_extra_providers.append(("mdn_docs", mdn_provider))
    search_orchestrator = search_orchestrator_cls(
        live_web_fn=live_web_search_fn,
        ephemeral_enrich_fn=ephemeral_deep_web_search_fn,
        verify_fn=verify_grounding_fn,
        format_block_fn=format_web_context_block_fn,
        extra_providers=active_extra_providers,
    )

    session_search_notes_block = ""
    if (
        session_id
        and not is_tiny_greeting_early
        and not is_memory_recall_query
        and not req_continue_last
        and not is_davom_et_msg
        and not is_meta_self_q
        and not effective_workspace_active
        and not is_webapp_req
        and not is_pure_coding_puzzle
        and not _cancelled_pre_web
        and not runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch)
    ):
        try:
            _digest_q = effective_web_search_query or query_for_model
            session_search_notes_block = get_session_topic_digests_fn(
                session_id,
                max_items=2,
                max_tokens_per_item=60,
                exclude_query=_digest_q,
                count_tokens_fn=runtime.count_prompt_tokens,
            )
        except Exception as digest_exc:
            print(f"[SessionSearchNotes][NonFatal] {digest_exc}", flush=True)

    if should_run_live_web:
        yield trace_emitter.status_stage("searching", detail="Jonli manbalar va rasmiy bazalar tekshirilmoqda...")
        yield trace_emitter.trace_sse(
            "agent_retrieval_started",
            source="web_search",
            query=effective_web_search_query[:120],
            skipped=False,
        )
        t_web_start = time.perf_counter()
        web_timeout_cfg = normalize_web_timeout_sec_fn(
            active_runtime_settings.get("web_search_timeout_sec", default_web_timeout_sec)
        )
        if chat_run_mode == "fast":
            if effective_ephemeral_search and (
                needs_wiki_tables_fn(effective_web_search_query)
                or needs_deep_wiki_sections_fn(effective_web_search_query)
            ):
                web_timeout_cfg = max(web_timeout_cfg, 3.8)
            else:
                web_timeout_cfg = min(web_timeout_cfg, fast_web_timeout_sec)
        elif effective_ephemeral_search and needs_wiki_tables_fn(effective_web_search_query):
            web_timeout_cfg = max(web_timeout_cfg, 4.5)

        search_max_results = 4 if chat_run_mode == "fast" else 5
        search_max_ctx_tokens = 600 if chat_run_mode == "fast" else 900
        orch_res = search_orchestrator.search(
            effective_web_search_query,
            knowledge_lane=knowledge_lane,
            max_results=search_max_results,
            timeout=web_timeout_cfg,
            allow_ephemeral_enrich=bool(effective_ephemeral_search and chat_run_mode != "fast"),
            rag_sources=combined_sources,
            cancel_check=lambda: runtime.is_cancelled(session_id, my_session_req_id, my_stop_epoch),
            session_id=session_id,
            use_token_budget_packer=True,
            max_context_tokens=search_max_ctx_tokens,
            count_tokens_fn=runtime.count_prompt_tokens,
        )
        ephemeral_search_hits = orch_res.to_legacy_hits()
        web_context_block = orch_res.web_context
        web_warning = orch_res.warning
        source_verification = orch_res.verification
        web_dur_ms = max(0, int((time.perf_counter() - t_web_start) * 1000))
        yield trace_emitter.trace_sse(
            "agent_retrieval_completed",
            source="web_search",
            hits_count=len(ephemeral_search_hits),
            duration_ms=web_dur_ms,
            skipped=False,
            top_titles=[str(h.get("title") or h.get("source") or "")[:60] for h in ephemeral_search_hits[:3]],
        )

        if ephemeral_search_hits:
            yield f"data: {json.dumps({'type': 'ephemeral_search_info', 'persisted': False, 'verified': bool(source_verification.get('verified')), 'trust_level': str(source_verification.get('trust_level') or 'web'), 'sources': len(ephemeral_search_hits), 'hits': [{'title': h.get('title', ''), 'url': h.get('url', ''), 'source': h.get('source', '')} for h in ephemeral_search_hits]})}\n\n"
            dom_preview: List[str] = []
            for h in ephemeral_search_hits:
                s_dom = str(h.get("source") or "").strip()
                if s_dom and s_dom not in dom_preview:
                    dom_preview.append(s_dom)
            dom_str = ", ".join(dom_preview[:3])
            search_detail = f"{dom_str} ({len(ephemeral_search_hits)} ta manba)" if dom_str else f"{len(ephemeral_search_hits)} ta manba"
            yield trace_emitter.status_stage("searching", detail=search_detail)
        elif web_warning:
            yield trace_emitter.status_stage("reading", detail=web_warning)

    if searching_stage_opened:
        yield trace_emitter.close_stage(
            "searching",
            detail=f"RAG: {len(combined_sources)} ta · Web: {len(ephemeral_search_hits)} ta",
        )

    if source_verification.get("drop_stale_rag"):
        context_grounding_parts.clear()
        combined_sources.clear()

    if session_search_notes_block:
        dynamic_grounding_suffix += "\n\n" + session_search_notes_block
    if context_grounding_parts:
        dynamic_grounding_suffix += "\n\n<context>\n" + "\n\n".join(context_grounding_parts) + "\n</context>"
    if web_context_block:
        ver_note = str(source_verification.get("verification_note") or "").strip()
        if ver_note and ver_note not in web_context_block:
            dynamic_grounding_suffix += f"\n\n{web_context_block}\n{ver_note}"
        else:
            dynamic_grounding_suffix += "\n\n" + web_context_block
    elif web_plan.emit_empty_web_guard:
        dynamic_grounding_suffix += "\n\n" + empty_web_search_web_context

    return GroundingRetrievalResult(
        knowledge_lane=knowledge_lane,
        is_live_news_lane=is_live_news_lane,
        will_run_rag=will_run_rag,
        context_grounding_parts=context_grounding_parts,
        ephemeral_search_hits=ephemeral_search_hits,
        web_context_block=web_context_block,
        web_search_is_enabled=web_search_is_enabled,
        should_run_live_web=should_run_live_web,
        source_verification=source_verification,
        dynamic_grounding_suffix=dynamic_grounding_suffix,
        search_orchestrator=search_orchestrator,
    )


def build_preflight_and_workspace_grounding(
    *,
    dynamic_grounding_suffix: str,
    req_continue_last: bool,
    req_images: Optional[List[Any]],
    req_image_base64: Optional[str],
    req_terminal_context: Optional[str],
    req_project_title: Optional[str],
    req_workspace_files: Optional[Dict[str, str]],
    req_active_file: Optional[str],
    code_trace_note: str,
    combined_runtime_errors: List[str],
    preview_dom_report_clean: str,
    chat_profile: str,
    route_mode: str,
    effective_workspace_active: bool,
    is_short_snippet_req: bool,
    is_standalone_js_problem: bool,
    is_davom_et_msg: bool,
    active_proj: Optional[Dict[str, Any]],
    q_low: str,
    query_for_model: str,
    nlp: Dict[str, Any],
    context_grounding_parts: List[str],
    max_ocr_chat_images: int,
    extract_text_from_base64_fn: Callable[..., Dict[str, Any]],
    format_ocr_results_for_prompt_fn: Callable[[List[Dict[str, Any]]], str],
    validate_html_js_dom_sync_fn: Callable[[Dict[str, str]], Dict[str, Any]],
    build_selective_workspace_context_fn: Callable[..., str],
    classify_rag_domain_fn: Callable[[str], Tuple[str, Tuple[str, ...]]],
    retrieve_hybrid_knowledge_fn: Callable[..., List[Dict[str, Any]]],
    filter_and_pack_rag_results_fn: Callable[..., Tuple[List[Dict[str, Any]], str]],
    inspect_js_code_patterns_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    validate_html_onclick_and_js_fn: Optional[Callable[[Dict[str, str]], Dict[str, Any]]] = None,
) -> Generator[str, None, PreflightGroundingResult]:
    """
    Runs offline image OCR, workspace pre-flight diagnostics (JS syntax, onclick, DOM IDs,
    Python AST, JSON, stack-trace line hints), selective workspace context building,
    security card retrieval, and terminal/preview error blocks.
    """
    if inspect_js_code_patterns_fn is None:
        from code_verifier import inspect_js_code_patterns as inspect_js_code_patterns_fn
    if validate_html_onclick_and_js_fn is None:
        from workspace_context import validate_html_onclick_and_js as validate_html_onclick_and_js_fn
    if not req_continue_last and (req_images or req_image_base64):
        ocr_inputs: List[Tuple[str, str, str]] = []
        if req_image_base64:
            ocr_inputs.append((req_image_base64, "biriktirilgan_rasm.png", "auto"))
        for idx_img, img_att in enumerate(req_images or [], start=1):
            if len(ocr_inputs) >= max_ocr_chat_images:
                break
            if img_att and getattr(img_att, "image_base64", None):
                ocr_inputs.append((
                    img_att.image_base64,
                    getattr(img_att, "filename", None) or f"rasm_{idx_img}.png",
                    getattr(img_att, "mode", None) or "auto",
                ))
        if ocr_inputs:
            yield f"data: {json.dumps({'type': 'status', 'stage': 'ocr', 'text': 'Rasmdan matn o‘qilmoqda...'}, ensure_ascii=False)}\n\n"
            ocr_results: List[Dict[str, Any]] = []
            for b64_item, fname_item, mode_item in ocr_inputs:
                ocr_res = extract_text_from_base64_fn(b64_item, filename=fname_item, mode=mode_item)
                ocr_results.append(ocr_res)
            ocr_prompt_block = format_ocr_results_for_prompt_fn(ocr_results)
            if ocr_prompt_block:
                dynamic_grounding_suffix += "\n\n" + ocr_prompt_block
            yield f"data: {json.dumps({'type': 'ocr_info', 'images': [{'filename': r.get('filename'), 'ok': r.get('ok'), 'line_count': r.get('line_count', 0), 'avg_confidence': r.get('avg_confidence', 0.0), 'text_preview': str(r.get('text') or '')[:300], 'error': r.get('error', '')} for r in ocr_results], 'injected_chars': len(ocr_prompt_block)}, ensure_ascii=False)}\n\n"

    if not req_continue_last and code_trace_note:
        dynamic_grounding_suffix += code_trace_note

    term_ctx = (req_terminal_context or "").strip()
    preview_err_list = combined_runtime_errors[:8]
    preflight_live_ws_map: Dict[str, str] = {}
    preflight_trace_locs: List[Tuple[str, int, str]] = []
    if chat_profile != "casual" and not req_continue_last and effective_workspace_active:
        preflight_live_ws_map = dict((active_proj.get("files") if active_proj else None) or {})
        if req_workspace_files:
            for fk, fv in req_workspace_files.items():
                if isinstance(fv, str) and fv.strip():
                    preflight_live_ws_map[fk] = fv
        if preflight_live_ws_map:
            try:
                onclick_pf = validate_html_onclick_and_js_fn(preflight_live_ws_map)
                for se_pf in (onclick_pf.get("js_syntax_errors") or [])[:3]:
                    preflight_trace_locs.append((
                        str(se_pf.get("file") or "index.html"),
                        int(se_pf.get("line") or 1),
                        str(se_pf.get("message") or "JS sintaksis xatosi"),
                    ))
                for mh_pf in (onclick_pf.get("missing_handlers") or [])[:2]:
                    preflight_trace_locs.append((
                        str(mh_pf.get("file") or "index.html"),
                        int(mh_pf.get("line") or 1),
                        str(mh_pf.get("message") or "Inline funksiya topilmadi"),
                    ))
            except Exception:
                pass
            try:
                dom_res = validate_html_js_dom_sync_fn(preflight_live_ws_map)
                if not dom_res.get("ok") and dom_res.get("missing_ids"):
                    miss_ids = dom_res["missing_ids"][:3]
                    for fn_k, f_body in preflight_live_ws_map.items():
                        if fn_k.lower().endswith((".js", ".mjs", ".ts", ".tsx", ".jsx")):
                            for mid in miss_ids:
                                for idx_ln, ln_txt in enumerate(f_body.splitlines(), start=1):
                                    if mid in ln_txt:
                                        preflight_trace_locs.append((fn_k, idx_ln, f"[DOM] '#{mid}' ID index.html da topilmadi"))
                                        break
            except Exception:
                pass
            for fn_k, f_body in preflight_live_ws_map.items():
                if len(preflight_trace_locs) >= 5:
                    break
                low_k = fn_k.lower()
                if low_k.endswith((".js", ".mjs", ".ts", ".tsx", ".jsx")):
                    g_res = inspect_js_code_patterns_fn(f_body)
                    for h in (g_res.get("hazards") or [])[:2]:
                        preflight_trace_locs.append((fn_k, int(h.get("line") or 1), f"[JSGuard] {h.get('message', '')}"))
                elif low_k.endswith(".py"):
                    try:
                        ast.parse(f_body)
                    except SyntaxError as exc:
                        preflight_trace_locs.append((fn_k, int(exc.lineno or 1), f"[Python] SyntaxError: {exc.msg}"))
                elif low_k.endswith(".json"):
                    try:
                        json.loads(f_body)
                    except json.JSONDecodeError as exc:
                        preflight_trace_locs.append((fn_k, int(exc.lineno or 1), f"[JSON] {exc.msg}"))

            trace_blobs = "\n".join([term_ctx] + preview_err_list)
            if trace_blobs and len(preflight_trace_locs) < 6:
                for m_tr in re.finditer(r"([a-zA-Z0-9_\-\./]+\.(?:js|ts|tsx|jsx|py|html|css|sql|json))(?::(\d+)|\",\s*line\s+(\d+))", trace_blobs):
                    cand_fn = m_tr.group(1)
                    cand_ln = int(m_tr.group(2) or m_tr.group(3) or 1)
                    matched_fn = next((k for k in preflight_live_ws_map if k == cand_fn or k.endswith("/" + cand_fn)), None)
                    if matched_fn and all(x[0] != matched_fn or x[1] != cand_ln for x in preflight_trace_locs):
                        preflight_trace_locs.append((matched_fn, cand_ln, "Terminal/Preview xato nuqtasi"))
                        if len(preflight_trace_locs) >= 6:
                            break

    if chat_profile != "casual" and effective_workspace_active and not is_short_snippet_req and not is_standalone_js_problem:
        virtual_proj = active_proj or {
            "title": (req_project_title or "").strip() or "Web Loyiha",
            "files": req_workspace_files or {},
            "plan_markdown": "",
        }
        dynamic_grounding_suffix += build_selective_workspace_context_fn(
            virtual_proj,
            q_low,
            live_files=req_workspace_files,
            active_file=req_active_file,
            read_only=(route_mode == "workspace_read"),
            error_hints=preflight_trace_locs,
        )
        if not req_continue_last and not is_davom_et_msg and not context_grounding_parts:
            try:
                ws_rag_target, ws_tech_cats = classify_rag_domain_fn(query_for_model)
                if ws_rag_target == "tech" and "security" in (ws_tech_cats or ()):
                    ws_sec_hits = retrieve_hybrid_knowledge_fn(
                        query_for_model,
                        use_rag_flag=True,
                        nlp=nlp,
                        top_k=1,
                        workspace_files=None,
                        route_mode="knowledge_rag",
                        rag_target="tech",
                        tech_categories=("security",),
                    )
                    if ws_sec_hits:
                        _, ws_sec_packed = filter_and_pack_rag_results_fn(
                            ws_sec_hits,
                            query=query_for_model,
                            max_docs=1,
                            max_chars=650,
                        )
                        if ws_sec_packed:
                            dynamic_grounding_suffix += f"\n\n<tech_security_guide>\n{ws_sec_packed}\n</tech_security_guide>"
            except Exception:
                pass

    if term_ctx and chat_profile != "casual" and not req_continue_last:
        dedup_term_lines = []
        q_norm_low = re.sub(r"\s+", " ", query_for_model).lower()
        for tln in term_ctx.splitlines():
            tln_clean = tln.strip()
            if not tln_clean:
                continue
            sig = re.sub(r"\s+", " ", tln_clean).lower()
            if len(sig) >= 18 and sig in q_norm_low:
                continue
            dedup_term_lines.append(tln)
        dedup_term_ctx = "\n".join(dedup_term_lines).strip()
        if dedup_term_ctx:
            dynamic_grounding_suffix += f"\n\n[Studio Terminali chiqishi (xatolar/ijro):\n{dedup_term_ctx[:850]}\n]"

    if preview_err_list and not req_continue_last:
        dynamic_grounding_suffix += (
            "\n\n[Terminal va Preview runtime xatolari:\n"
            + "\n".join(f"- {err[:240]}" for err in preview_err_list)
            + "\n]"
        )
    if preview_dom_report_clean and not req_continue_last:
        dynamic_grounding_suffix += (
            "\n\n[Preview oynasi DOM va layout tekshiruvi (aynan shu muammolarni tuzat):\n"
            + preview_dom_report_clean
            + "\n]"
        )

    if preflight_trace_locs and preflight_live_ws_map:
        pre_lines = ["\n\n[OLDINDAN ANIQLANGAN XATOLAR (Pre-Flight Diagnostika — aynan shu joylarni tuzat):"]
        for fn_loc, ln_loc, msg_loc in preflight_trace_locs[:5]:
            pre_lines.append(f"- {fn_loc}:{ln_loc} — {msg_loc}")
            src_lns = (preflight_live_ws_map.get(fn_loc) or "").splitlines()
            if 1 <= ln_loc <= len(src_lns):
                w_start = max(1, ln_loc - 2)
                w_end = min(len(src_lns), ln_loc + 2)
                for s_idx in range(w_start, w_end + 1):
                    marker = ">>" if s_idx == ln_loc else "  "
                    pre_lines.append(f"    {marker} {s_idx:>4} | {src_lns[s_idx - 1][:130]}")
        pre_lines.append("]")
        dynamic_grounding_suffix += "\n".join(pre_lines)

    return PreflightGroundingResult(
        dynamic_grounding_suffix=dynamic_grounding_suffix,
        term_ctx=term_ctx,
        preflight_live_ws_map=preflight_live_ws_map,
        preview_err_list=preview_err_list,
    )
