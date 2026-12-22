"""
Declarative Rule Registry for `pipeline_router.py`.

Replaces deeply nested `if/elif` chains inside `route_user_request()` and
`should_trigger_live_web_search()` with ordered, inspectable, testable rules
without introducing circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Generic, Optional, Sequence, Tuple, TypeVar

TResult = TypeVar("TResult")


@dataclass(frozen=True)
class RouteContext:
    """Normalized request snapshot evaluated by `ROUTE_RULES`."""

    raw: str
    norm: str
    workspace_active: bool
    has_nonempty_files: bool
    explicit_use_rag: bool
    is_webapp_request: bool
    is_continue_last: bool
    is_standalone_code_problem: bool
    is_memory_recall: bool
    is_host_repo: bool
    is_meta_q: bool = False
    meta_q_reason: str = ""
    is_advisory_q: bool = False
    has_edit_cue: bool = False
    has_read_cue: bool = False
    has_explicit_ws_cue: bool = False


@dataclass(frozen=True)
class WebGateContext:
    """Normalized web-search gate snapshot evaluated by `WEB_GATE_RULES`."""

    raw: str
    norm: str
    route_mode: str
    skip_rag_reason: Optional[str]
    knowledge_lane: Optional[str]
    rag_hits_count: int
    rag_top_confidence: int


@dataclass(frozen=True)
class RoutingRule(Generic[TResult]):
    """A single priority-ordered routing or gating rule."""

    name: str
    priority: int
    description: str
    match: Callable[[Any], Optional[TResult]]


def sort_rules(rules: Sequence[RoutingRule[TResult]]) -> Tuple[RoutingRule[TResult], ...]:
    """
    Sort rules deterministically by ascending `priority` (preserving declaration
    order on ties) and reject duplicate rule names early.
    """
    seen: set[str] = set()
    for rule in rules:
        if not rule.name or not rule.name.strip():
            raise ValueError("RoutingRule.name must be non-empty")
        if rule.name in seen:
            raise ValueError(f"Duplicate RoutingRule name: {rule.name!r}")
        seen.add(rule.name)
    return tuple(sorted(rules, key=lambda r: r.priority))


def trace_rules(
    ctx: Any,
    rules: Sequence[RoutingRule[TResult]],
) -> Tuple[Optional[TResult], Optional[str]]:
    """
    Evaluate rules in order and return `(result, matched_rule_name)` for the
    first rule returning a non-`None` result.
    """
    for rule in rules:
        result = rule.match(ctx)
        if result is not None:
            return result, rule.name
    return None, None


def evaluate_route_rules(
    ctx: RouteContext,
    rules: Sequence[RoutingRule[TResult]],
    *,
    default: Optional[TResult] = None,
) -> Optional[TResult]:
    result, _ = trace_rules(ctx, rules)
    return default if result is None else result


def evaluate_web_gate_rules(
    ctx: WebGateContext,
    rules: Sequence[RoutingRule[Tuple[bool, str]]],
    *,
    default: Tuple[bool, str] = (False, "covered_by_offline_rag"),
) -> Tuple[bool, str]:
    result, _ = trace_rules(ctx, rules)
    return default if result is None else result


def describe_rules(
    rules: Sequence[RoutingRule[Any]],
) -> Tuple[Dict[str, Any], ...]:
    """Return a JSON-safe introspection view of registered rules."""
    return tuple(
        {
            "name": rule.name,
            "priority": rule.priority,
            "description": rule.description,
        }
        for rule in rules
    )
