"""Tool 2: Web search through Tavily (via the langchain-tavily integration)."""

from __future__ import annotations

from langchain_tavily import TavilySearch

from ..audit import AUDIT
from ..config import ConfigError, require_keys


class SearchError(RuntimeError):
    pass


def web_search(query: str, max_results: int = 5, include_domains: list[str] | None = None) -> list[dict]:
    """Return a list of {title, url, content} dicts. Raises SearchError on API failure."""
    try:
        require_keys(need_llm=False)  # search needs only the Tavily key (no-LLM runs have no Groq key)
    except ConfigError as e:  # a SearchError is logged by the caller; a ConfigError would stop the run
        raise SearchError(str(e)) from e
    tool = TavilySearch(max_results=max_results, include_domains=include_domains or None)
    scope = f" (only {', '.join(include_domains)})" if include_domains else ""
    try:
        res = tool.invoke({"query": query})
    except Exception as e:  # network errors, quota, invalid key...
        AUDIT.record("third-party", query, "error", type(e).__name__ + scope, service="Tavily search")
        raise SearchError(f"Tavily search failed for {query!r}: {e}") from e
    if isinstance(res, str):  # the tool returns an error string instead of raising in some cases
        raise SearchError(res)
    if isinstance(res, dict) and res.get("error"):
        raise SearchError(str(res["error"]))
    AUDIT.record("third-party", query, f"{len(res.get('results', []))} results", scope.strip(),
                 service="Tavily search")
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "content": (r.get("content") or "")[:500]}
        for r in res.get("results", [])
    ]
