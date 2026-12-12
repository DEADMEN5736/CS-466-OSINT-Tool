"""Tool 2: Web search through Tavily (via the langchain-tavily integration)."""

from __future__ import annotations

import re
import threading

from langchain_tavily import TavilySearch

from ..audit import AUDIT
from .. import cancel
from ..config import ConfigError, require_keys


class SearchError(RuntimeError):
    pass


class SearchUnavailable(SearchError):
    """Tavily refused the key or the plan is used up: every further search this run would fail the same way.

    Raised once with the reason (`repeat` False), then without calling Tavily again (`repeat` True), so a
    caller can log the problem once and stop searching instead of collecting the same error five times."""

    def __init__(self, message: str, repeat: bool = False):
        super().__init__(message)
        self.repeat = repeat


# 401/403: bad or missing key; 432/433: Tavily's plan / pay-as-you-go limits. 429 (rate limit) is transient.
_FATAL = re.compile(r"\b(401|403|432|433)\b|unauthori[sz]ed|invalid api key|usage limit|exceeds your plan", re.I)
_lock = threading.Lock()
_unavailable: str | None = None  # why search is off for the rest of this run


def reset() -> None:
    """Start of a run: try Tavily again (the key may have been fixed, or the plan renewed)."""
    global _unavailable
    with _lock:
        _unavailable = None


def _fail(query: str, scope: str, message: str) -> SearchError:
    """Audit the failed lookup and build the error to raise (switching search off on fatal errors)."""
    global _unavailable
    AUDIT.record("third-party", query, "error", (message[:200] + scope).strip(), service="Tavily search")
    if _FATAL.search(message):
        with _lock:
            _unavailable = f"Tavily web search unavailable: {message}"
        return SearchUnavailable(f"Tavily web search unavailable ({message.strip()}). Check TAVILY_API_KEY and "
                                 "the plan's remaining credits; the rest of this run's searches are skipped.")
    return SearchError(f"Tavily search failed for {query!r}: {message}")


def web_search(query: str, max_results: int = 5, include_domains: list[str] | None = None) -> list[dict]:
    """Return a list of {title, url, content} dicts. Raises SearchError on API failure."""
    cancel.check()
    try:
        require_keys(need_llm=False)  # search needs only the Tavily key (no-LLM runs have no Groq key)
    except ConfigError as e:  # a SearchError is logged by the caller; a ConfigError would stop the run
        raise SearchError(str(e)) from e
    with _lock:
        off = _unavailable
    if off:
        raise SearchUnavailable(off, repeat=True)
    tool = TavilySearch(max_results=max_results, include_domains=include_domains or None)
    scope = f" (only {', '.join(include_domains)})" if include_domains else ""
    try:
        res = cancel.run(tool.invoke, {"query": query})
    except Exception as e:  # network errors, quota, invalid key...
        raise _fail(query, scope, f"{type(e).__name__}: {e}") from e
    if isinstance(res, str):  # the tool returns an error string instead of raising in some cases
        raise _fail(query, scope, res)
    if isinstance(res, dict) and res.get("error"):
        raise _fail(query, scope, str(res["error"]))
    AUDIT.record("third-party", query, f"{len(res.get('results', []))} results", scope.strip(),
                 service="Tavily search")
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "content": (r.get("content") or "")[:500]}
        for r in res.get("results", [])
    ]
