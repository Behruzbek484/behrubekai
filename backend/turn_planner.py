"""
Yagona burilish rejalashtiruvchisi (Single Source of Truth):
- `analyze_turn_signals()`: foydalanuvchi xabarining barcha asosiy signallarini
  har bir burilishda FAQAT 1 marta hisoblaydi (takroriy regex/classifier chaqiruvlarisiz).
- `resolve_followup_search()`: qisqa ishoraviy/e'tiroz follow-up qidiruvlarini hal qiladi.
- `plan_web_search()`: jonli qidiruv (`should_run_live_web`), bo'sh-qidiruv himoyasi
  (`emit_empty_web_guard`) va modelning `web_search` tool huquqini (`enable_model_web_tool`)
  bitta tushunarli qaror va inson o'qiy oladigan `reason` bilan qaytaradi.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

from pipeline_router import (
    RouteDecision,
    is_conversational_or_direct_llm_query,
    is_creative_or_text_editing_request,
    is_formal_letter_or_translation_or_coding,
    is_live_news_query,
    is_meta_or_self_query,
    is_personal_health_or_status_update,
    is_simple_greeting_or_casual,
    route_user_request,
    should_enable_model_rag_search_tool,
    should_enable_model_web_search_tool,
    should_trigger_live_web_search,
)

_RECENT_YEAR_RE = re.compile(r"\b(?:202[4-9]|203\d)\b")
_EXPLICIT_WEB_CUE_TOKENS = ("qidir", "internet", "web", "google", "search", "tarmoq")


@dataclass(frozen=True)
class TurnSignals:
    """Har bir foydalanuvchi burilishida faqat 1 marta hisoblanadigan sof signallar."""

    raw: str
    norm_lower: str
    is_memory_recall: bool
    is_meta_self: bool
    meta_self_reason: str
    is_assistant_self: bool
    is_direct_conv: bool
    direct_conv_reason: str
    is_simple_greeting: bool
    is_creative_or_editing: bool
    is_formal_or_translation: bool
    formal_or_translation_reason: str
    is_live_news: bool
    has_recent_year: bool
    is_personal_health: bool


@dataclass(frozen=True)
class FollowupSearchResolution:
    """Follow-up / faktik e'tiroz qidiruvi yechimi."""

    effective_query: str
    is_followup_search: bool
    route_decision: RouteDecision
    reason: str


@dataclass(frozen=True)
class WebSearchPlan:
    """Jonli qidiruv, bo'sh-qidiruv himoyasi va model tool huquqining yagona qarori."""

    should_run_live_web: bool
    reason: str
    auto_live_web: bool
    auto_live_web_reason: str
    is_strong_offline_general: bool
    ephemeral_lane_eligible: bool
    emit_empty_web_guard: bool
    enable_model_web_tool: bool


def analyze_turn_signals(
    message: str,
    *,
    is_memory_recall: Optional[bool] = None,
    memory_recall_fn: Optional[Callable[[str], bool]] = None,
) -> TurnSignals:
    """Xabarning barcha asosiy klassifikatsiya signallarini bir marta hisoblaydi."""
    raw = (message or "").strip()
    norm_lower = raw.lower()

    if is_memory_recall is None:
        if memory_recall_fn is not None:
            resolved_memory_recall = bool(memory_recall_fn(raw))
        else:
            try:
                from chat_memory import is_memory_recall_query as _cm_is_memory_recall

                resolved_memory_recall = bool(_cm_is_memory_recall(raw))
            except Exception:
                resolved_memory_recall = False
    else:
        resolved_memory_recall = bool(is_memory_recall)

    is_meta_self, meta_self_reason = is_meta_or_self_query(raw)
    is_direct_conv, direct_conv_reason = is_conversational_or_direct_llm_query(raw)
    is_simple_greeting = is_simple_greeting_or_casual(raw)
    is_creative_or_editing = is_creative_or_text_editing_request(raw)
    is_formal_or_translation, formal_reason = is_formal_letter_or_translation_or_coding(raw)
    is_personal_health = is_personal_health_or_status_update(raw)
    is_live_news = False if is_personal_health else is_live_news_query(raw)
    has_recent_year = bool(_RECENT_YEAR_RE.search(norm_lower))

    return TurnSignals(
        raw=raw,
        norm_lower=norm_lower,
        is_memory_recall=resolved_memory_recall,
        is_meta_self=is_meta_self,
        meta_self_reason=meta_self_reason,
        is_assistant_self=(meta_self_reason == "meta:assistant_self"),
        is_direct_conv=is_direct_conv,
        direct_conv_reason=direct_conv_reason,
        is_simple_greeting=is_simple_greeting,
        is_creative_or_editing=is_creative_or_editing,
        is_formal_or_translation=is_formal_or_translation,
        formal_or_translation_reason=formal_reason,
        is_live_news=is_live_news,
        has_recent_year=has_recent_year,
        is_personal_health=is_personal_health,
    )


def resolve_followup_search(
    signals: TurnSignals,
    *,
    prior_turns: Sequence[dict[str, Any]],
    route_decision: RouteDecision,
    effective_workspace_active: bool,
    resolve_contextual_fn: Callable[[str, Sequence[dict[str, Any]]], Tuple[str, bool]],
    is_disagreement_fn: Callable[[str], bool],
    is_followup_cmd_fn: Callable[[str], bool],
    route_fn: Callable[..., RouteDecision] = route_user_request,
) -> FollowupSearchResolution:
    """
    'qidirib ko'r', 'tekshir', 'batafsil qidir' yoki faktik e'tirozli follow-up
    so'rovlarni bitta joyda hal qiladi. Xotira eslash so'rovlari hech qachon
    tashqi web-qidiruv follow-up ga aylantirilmaydi.
    """
    if signals.is_memory_recall:
        return FollowupSearchResolution(
            effective_query=signals.raw,
            is_followup_search=False,
            route_decision=route_decision,
            reason="skip:memory_recall",
        )

    eff_query, is_followup = resolve_contextual_fn(signals.raw, prior_turns)
    if not is_followup:
        return FollowupSearchResolution(
            effective_query=signals.raw,
            is_followup_search=False,
            route_decision=route_decision,
            reason="not_followup",
        )

    if effective_workspace_active and not any(tok in signals.norm_lower for tok in _EXPLICIT_WEB_CUE_TOKENS):
        return FollowupSearchResolution(
            effective_query=signals.raw,
            is_followup_search=False,
            route_decision=route_decision,
            reason="skip:workspace_no_web_cue",
        )

    if is_disagreement_fn(signals.raw) and not is_followup_cmd_fn(signals.raw):
        prev_route = route_fn(eff_query, has_workspace=False, has_project=False)
        if prev_route.knowledge_lane not in ("general_rag", "live_news"):
            return FollowupSearchResolution(
                effective_query=signals.raw,
                is_followup_search=False,
                route_decision=route_decision,
                reason=f"skip:disagreement_lane_{prev_route.knowledge_lane}",
            )
        if route_decision.mode == "simple_chat" and not effective_workspace_active:
            return FollowupSearchResolution(
                effective_query=eff_query,
                is_followup_search=True,
                route_decision=prev_route,
                reason=f"followup:disagreement_promote_{prev_route.knowledge_lane}",
            )

    return FollowupSearchResolution(
        effective_query=eff_query,
        is_followup_search=True,
        route_decision=route_decision,
        reason="followup:contextual_search",
    )


def compute_model_web_tool_enabled(
    signals: TurnSignals,
    *,
    web_search_enabled: bool,
    chat_run_mode: Optional[str],
    knowledge_lane: str,
    effective_workspace_active: bool,
    is_webapp_req: bool,
    is_project_code_task: bool,
    is_continue_last: bool,
    is_davom_et_msg: bool,
    is_tiny_greeting: bool,
    is_pure_coding_puzzle: bool,
    is_followup_search_req: bool,
    has_offline_rag_hits: bool,
) -> bool:
    """Precomputed `TurnSignals` orqali model `web_search` tool ruxsatini qayta regexsiz hisoblaydi."""
    return should_enable_model_web_search_tool(
        web_search_enabled=web_search_enabled,
        chat_run_mode=chat_run_mode,
        knowledge_lane=knowledge_lane,
        effective_workspace_active=effective_workspace_active,
        is_webapp_req=is_webapp_req,
        is_project_code_task=is_project_code_task,
        is_continue_last=is_continue_last,
        is_davom_et_msg=is_davom_et_msg,
        is_tiny_greeting=is_tiny_greeting,
        is_meta_self_q=signals.is_meta_self,
        is_direct_conv_q=signals.is_direct_conv,
        is_pure_coding_puzzle=is_pure_coding_puzzle,
        is_memory_recall_query=signals.is_memory_recall,
        is_followup_search_req=is_followup_search_req,
        has_offline_rag_hits=has_offline_rag_hits,
        is_creative_or_editing=signals.is_creative_or_editing,
        is_formal_or_translation=signals.is_formal_or_translation,
    )


def compute_model_rag_tool_enabled(
    signals: TurnSignals,
    *,
    chat_run_mode: Optional[str],
    is_webapp_req: bool,
    is_project_code_task: bool,
    is_continue_last: bool,
    is_davom_et_msg: bool,
    is_tiny_greeting: bool,
    is_followup_search_req: bool,
) -> bool:
    """Precomputed `TurnSignals` orqali model `rag_search` tool ruxsatini hisoblaydi."""
    return should_enable_model_rag_search_tool(
        chat_run_mode=chat_run_mode,
        is_webapp_req=is_webapp_req,
        is_project_code_task=is_project_code_task,
        is_continue_last=is_continue_last,
        is_davom_et_msg=is_davom_et_msg,
        is_tiny_greeting=is_tiny_greeting,
        is_meta_self_q=signals.is_meta_self,
        is_direct_conv_q=signals.is_direct_conv,
        is_memory_recall_query=signals.is_memory_recall,
        is_followup_search_req=is_followup_search_req,
        is_creative_or_editing=signals.is_creative_or_editing,
        is_formal_or_translation=signals.is_formal_or_translation,
    )


def plan_web_search(
    signals: TurnSignals,
    *,
    web_search_enabled: bool,
    ephemeral_search_requested: bool,
    route_decision: RouteDecision,
    combined_sources: Sequence[dict[str, Any]],
    is_followup_search_req: bool,
    is_continue_last: bool,
    is_davom_et_msg: bool,
    is_tiny_greeting_early: bool,
    is_pure_coding_puzzle: bool,
    effective_workspace_active: bool,
    is_webapp_req: bool,
    is_host_repo_req: bool,
    explicit_use_rag: bool = False,
    is_cancelled: bool = False,
    chat_run_mode: Optional[str] = None,
) -> WebSearchPlan:
    """
    Jonli qidiruv kerakmi, bo'sh natijada gallyutsinatsiya bloklanadimi va
    modelga `web_search` tool beriladimi — barcha qarorlarni bitta joyda chiqaradi.
    """
    knowledge_lane = route_decision.knowledge_lane
    rag_hits_count = len(combined_sources)
    rag_top_conf = max((int(s.get("confidence") or 0) for s in combined_sources), default=0)

    auto_live_web, auto_reason = should_trigger_live_web_search(
        signals.raw,
        rag_hits_count=rag_hits_count,
        route_mode=route_decision.mode,
        skip_rag_reason=route_decision.skip_rag_reason,
        rag_top_confidence=rag_top_conf,
        knowledge_lane=knowledge_lane,
    )

    # Faqat qisqa, juda ishonchli `facts_uz` javobi (jonli/yangi yil belgisisiz) oflaynda yetarli sanaladi.
    is_strong_offline_general = bool(
        knowledge_lane == "general_rag"
        and rag_hits_count > 0
        and rag_top_conf >= 95
        and len(signals.norm_lower.split()) <= 6
        and any(str(s.get("domain") or "") == "facts_uz" for s in combined_sources)
        and not signals.is_live_news
        and not signals.has_recent_year
    )

    effective_ephemeral = bool(web_search_enabled and ephemeral_search_requested)
    ephemeral_lane_eligible = bool(
        effective_ephemeral
        and not signals.is_direct_conv
        and not signals.is_meta_self
        and (
            knowledge_lane == "live_news"
            or (knowledge_lane == "general_rag" and not is_strong_offline_general)
            or is_followup_search_req
        )
    )

    block_reason = ""
    if not web_search_enabled:
        block_reason = "disabled:setting"
    elif is_cancelled:
        block_reason = "blocked:cancelled"
    elif is_continue_last or is_davom_et_msg:
        block_reason = "blocked:continue"
    elif signals.is_memory_recall:
        block_reason = "blocked:memory_recall"
    elif signals.is_meta_self:
        block_reason = f"blocked:{signals.meta_self_reason or 'meta_self'}"
    elif is_pure_coding_puzzle:
        block_reason = "blocked:coding_puzzle"
    elif is_webapp_req:
        block_reason = "blocked:webapp"
    elif is_host_repo_req:
        block_reason = "blocked:host_repo"
    elif effective_workspace_active and not is_followup_search_req:
        block_reason = "blocked:workspace"
    elif is_tiny_greeting_early and not is_followup_search_req:
        block_reason = "blocked:greeting"
    elif signals.is_direct_conv and not is_followup_search_req:
        block_reason = f"blocked:{signals.direct_conv_reason or 'direct_conv'}"

    if block_reason:
        should_run = False
        reason = block_reason
    elif is_followup_search_req:
        should_run = True
        reason = "run:followup_search"
    elif auto_live_web:
        should_run = True
        reason = f"run:auto_{auto_reason}"
    elif ephemeral_lane_eligible:
        should_run = True
        reason = f"run:ephemeral_{knowledge_lane}"
    else:
        should_run = False
        reason = (
            "skip:strong_offline_general"
            if is_strong_offline_general
            else f"skip:{auto_reason or knowledge_lane}"
        )

    is_live_news_lane = (knowledge_lane == "live_news") and not explicit_use_rag
    emit_empty_web_guard = bool(should_run or (is_live_news_lane and not signals.is_memory_recall))

    enable_tool = compute_model_web_tool_enabled(
        signals,
        web_search_enabled=web_search_enabled,
        chat_run_mode=chat_run_mode,
        knowledge_lane=knowledge_lane,
        effective_workspace_active=effective_workspace_active,
        is_webapp_req=is_webapp_req,
        is_project_code_task=False,
        is_continue_last=is_continue_last,
        is_davom_et_msg=is_davom_et_msg,
        is_tiny_greeting=is_tiny_greeting_early,
        is_pure_coding_puzzle=is_pure_coding_puzzle,
        is_followup_search_req=is_followup_search_req,
        has_offline_rag_hits=(rag_hits_count > 0),
    )

    return WebSearchPlan(
        should_run_live_web=should_run,
        reason=reason,
        auto_live_web=auto_live_web,
        auto_live_web_reason=auto_reason,
        is_strong_offline_general=is_strong_offline_general,
        ephemeral_lane_eligible=ephemeral_lane_eligible,
        emit_empty_web_guard=emit_empty_web_guard,
        enable_model_web_tool=enable_tool,
    )
