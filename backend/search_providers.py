"""
Unified SearchProvider adapters & SearchStrategy contract for `web_search.py`.

Eliminates copy-pasted HTTP JSON API provider functions (`google_cse`, `brave`,
`tavily`, `serper`) and replaces the monolithic nested `if/elif/else` wave
planner inside `live_web_search()` with uniform, testable strategy adapters.
Zero internal imports (pure stdlib) to avoid circular dependencies.
"""

from __future__ import annotations

import json
import os
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

RequestFn = Callable[..., Optional[str]]
NormalizeFn = Callable[..., List[Dict[str, str]]]
BuildRequestFn = Callable[
    [str, int, Mapping[str, str]],
    Tuple[str, str, Optional[bytes], Dict[str, str]],
]


@dataclass(frozen=True)
class SearchTask:
    """Single parallel fetch task executed inside a search wave."""

    provider: str
    fn: Callable[..., Any]
    args: Tuple[Any, ...] = ()
    kwargs: Dict[str, Any] = field(default_factory=dict)


def _extract_nested_items(data: Any, path: Tuple[str, ...]) -> Optional[List[Any]]:
    cur = data
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur if isinstance(cur, list) else None


@dataclass(frozen=True)
class JsonApiSearchAdapter:
    """Declarative adapter for an optional server-side JSON web search API."""

    name: str
    env_vars: Tuple[str, ...]
    max_query_len: int
    max_results_cap: int
    items_path: Tuple[str, ...]
    url_key: str
    title_key: str
    snippet_key: str
    max_bytes: int
    build_request: BuildRequestFn

    def is_configured(self, env: Optional[Mapping[str, str]] = None) -> bool:
        source = os.environ if env is None else env
        return all((source.get(var) or "").strip() for var in self.env_vars)

    def read_credentials(self, env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        source = os.environ if env is None else env
        return {var: (source.get(var) or "").strip() for var in self.env_vars}

    def search(
        self,
        query: str,
        *,
        max_results: int = 4,
        timeout: float = 3.0,
        request_fn: RequestFn,
        normalize_fn: NormalizeFn,
        env: Optional[Mapping[str, str]] = None,
    ) -> List[Dict[str, str]]:
        creds = self.read_credentials(env)
        clean_q = (query or "").strip()[: self.max_query_len]
        if not clean_q or not all(creds.values()):
            return []
        limit = max(1, min(int(max_results or 4), self.max_results_cap))
        url, method, body_bytes, extra_headers = self.build_request(clean_q, limit, creds)
        try:
            body = request_fn(
                url,
                method=method,
                body_bytes=body_bytes,
                timeout=timeout,
                max_bytes=self.max_bytes,
                extra_headers=extra_headers,
            )
            if not body:
                return []
            data = json.loads(body)
        except Exception:
            return []
        items = _extract_nested_items(data, self.items_path)
        if not items:
            return []
        tuples = [
            (
                str(it.get(self.url_key) or ""),
                str(it.get(self.title_key) or ""),
                str(it.get(self.snippet_key) or ""),
            )
            for it in items
            if isinstance(it, dict)
        ]
        return normalize_fn(tuples, max_results=max_results)


def _build_google_cse_request(
    clean_q: str,
    limit: int,
    creds: Mapping[str, str],
) -> Tuple[str, str, Optional[bytes], Dict[str, str]]:
    params = urllib.parse.urlencode(
        {"key": creds["GOOGLE_CSE_API_KEY"], "cx": creds["GOOGLE_CSE_CX"], "q": clean_q, "num": str(limit)}
    )
    return (
        f"https://www.googleapis.com/customsearch/v1?{params}",
        "GET",
        None,
        {"Accept": "application/json"},
    )


def _build_brave_request(
    clean_q: str,
    limit: int,
    creds: Mapping[str, str],
) -> Tuple[str, str, Optional[bytes], Dict[str, str]]:
    params = urllib.parse.urlencode({"q": clean_q, "count": str(limit)})
    return (
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        "GET",
        None,
        {"Accept": "application/json", "X-Subscription-Token": creds["BRAVE_SEARCH_API_KEY"]},
    )


def _build_tavily_request(
    clean_q: str,
    limit: int,
    creds: Mapping[str, str],
) -> Tuple[str, str, Optional[bytes], Dict[str, str]]:
    payload = json.dumps(
        {
            "query": clean_q,
            "max_results": limit,
            "search_depth": "basic",
            "include_answer": False,
        }
    ).encode("utf-8")
    return (
        "https://api.tavily.com/search",
        "POST",
        payload,
        {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {creds['TAVILY_API_KEY']}",
        },
    )


def _build_serper_request(
    clean_q: str,
    limit: int,
    creds: Mapping[str, str],
) -> Tuple[str, str, Optional[bytes], Dict[str, str]]:
    payload = json.dumps({"q": clean_q, "num": limit}).encode("utf-8")
    return (
        "https://google.serper.dev/search",
        "POST",
        payload,
        {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-KEY": creds["SERPER_API_KEY"],
        },
    )


GENERAL_API_ADAPTERS: Tuple[JsonApiSearchAdapter, ...] = (
    JsonApiSearchAdapter(
        name="google_cse",
        env_vars=("GOOGLE_CSE_API_KEY", "GOOGLE_CSE_CX"),
        max_query_len=180,
        max_results_cap=10,
        items_path=("items",),
        url_key="link",
        title_key="title",
        snippet_key="snippet",
        max_bytes=180_000,
        build_request=_build_google_cse_request,
    ),
    JsonApiSearchAdapter(
        name="brave",
        env_vars=("BRAVE_SEARCH_API_KEY",),
        max_query_len=180,
        max_results_cap=10,
        items_path=("web", "results"),
        url_key="url",
        title_key="title",
        snippet_key="description",
        max_bytes=200_000,
        build_request=_build_brave_request,
    ),
    JsonApiSearchAdapter(
        name="tavily",
        env_vars=("TAVILY_API_KEY",),
        max_query_len=200,
        max_results_cap=8,
        items_path=("results",),
        url_key="url",
        title_key="title",
        snippet_key="content",
        max_bytes=200_000,
        build_request=_build_tavily_request,
    ),
    JsonApiSearchAdapter(
        name="serper",
        env_vars=("SERPER_API_KEY",),
        max_query_len=180,
        max_results_cap=10,
        items_path=("organic",),
        url_key="link",
        title_key="title",
        snippet_key="snippet",
        max_bytes=200_000,
        build_request=_build_serper_request,
    ),
)

EXTERNAL_ADAPTER_BY_NAME: Dict[str, JsonApiSearchAdapter] = {
    adapter.name: adapter for adapter in GENERAL_API_ADAPTERS
}


def get_configured_adapter_names(
    adapters: Sequence[JsonApiSearchAdapter] = GENERAL_API_ADAPTERS,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[str, ...]:
    """Return configured adapter names in priority order without exposing secrets."""
    return tuple(adapter.name for adapter in adapters if adapter.is_configured(env))


def run_configured_adapters(
    query: str,
    *,
    max_results: int,
    timeout: float,
    request_fn: RequestFn,
    normalize_fn: NormalizeFn,
    adapters: Sequence[JsonApiSearchAdapter] = GENERAL_API_ADAPTERS,
    env: Optional[Mapping[str, str]] = None,
) -> List[Dict[str, str]]:
    """Run configured adapters in order and stop at the first non-empty response."""
    clean_q = (query or "").strip()
    if not clean_q:
        return []
    for adapter in adapters:
        if not adapter.is_configured(env):
            continue
        hits = adapter.search(
            clean_q,
            max_results=max_results,
            timeout=timeout,
            request_fn=request_fn,
            normalize_fn=normalize_fn,
            env=env,
        )
        if hits:
            return hits
    return []


@dataclass(frozen=True)
class SearchStrategyContext:
    """Normalized query flags passed to each uniform `SearchStrategy`."""

    clean_q: str
    max_results: int
    rem: float
    is_currency_q: bool
    is_weather_q: bool
    is_crypto_q: bool
    is_cyrillic_q: bool
    requested_sites: Tuple[str, ...]
    is_explicit_news_q: bool
    is_global_topic: bool
    use_uz_news_filter: bool
    has_configured_apis: bool


@dataclass(frozen=True)
class SearchStrategy:
    """Uniform interface for a search mode's Wave-1 and Wave-2 task planners."""

    name: str
    matches: Callable[[SearchStrategyContext], bool]
    build_wave1: Callable[[SearchStrategyContext], Tuple[List[SearchTask], float]]
    build_wave2: Callable[[SearchStrategyContext, Sequence[Dict[str, Any]], float], List[SearchTask]] = (
        lambda _ctx, _hits, _rem: []
    )


def select_search_strategy(
    ctx: SearchStrategyContext,
    strategies: Sequence[SearchStrategy],
) -> Optional[SearchStrategy]:
    """Return the first `SearchStrategy` matching `ctx`."""
    for strategy in strategies:
        if strategy.matches(ctx):
            return strategy
    return None
