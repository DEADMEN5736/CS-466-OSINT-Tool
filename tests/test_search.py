"""Tavily search: failures are attributed and audited, and a rejected key stops further searches."""

import pytest

from osint import graph
from osint.audit import AUDIT
from osint.tools import search


@pytest.fixture
def tavily(monkeypatch):
    """A fake Tavily whose answer the test sets; counts calls."""
    monkeypatch.setenv("TAVILY_API_KEY", "t")
    search.reset()
    AUDIT.reset()
    state = {"answer": {"results": []}, "calls": 0}

    class Fake:
        def __init__(self, max_results=5, include_domains=None):
            pass

        def invoke(self, args):
            state["calls"] += 1
            if isinstance(state["answer"], Exception):
                raise state["answer"]
            return state["answer"]

    monkeypatch.setattr(search, "TavilySearch", Fake)
    yield state
    search.reset()


def test_rejected_key_is_reported_once_and_stops_searching(tavily):
    tavily["answer"] = {"error": "Error 401: Unauthorized: missing or invalid API key."}
    with pytest.raises(search.SearchUnavailable) as first:
        search.web_search("X University staff directory")
    assert not first.value.repeat and "Tavily" in str(first.value) and "TAVILY_API_KEY" in str(first.value)
    with pytest.raises(search.SearchUnavailable) as again:
        search.web_search("X University employee handbook")
    assert again.value.repeat and tavily["calls"] == 1                # Tavily is not called again
    failed = [e for e in AUDIT.entries() if e["service"] == "Tavily search"]
    assert len(failed) == 1 and failed[0]["outcome"] == "error"        # the failed lookup is in the audit log
    search.reset()                                                     # next run tries again
    tavily["answer"] = {"results": [{"title": "t", "url": "https://www.x.edu/", "content": "c"}]}
    assert search.web_search("X University")[0]["url"] == "https://www.x.edu/"


def test_transient_errors_do_not_switch_search_off(tavily):
    tavily["answer"] = TimeoutError("read timed out")
    with pytest.raises(search.SearchError) as e:
        search.web_search("q1")
    assert not isinstance(e.value, search.SearchUnavailable) and "q1" in str(e.value)
    tavily["answer"] = {"results": []}
    assert search.web_search("q2") == [] and tavily["calls"] == 2


def test_discover_logs_a_search_outage_once(monkeypatch):
    calls = []

    def unavailable(q, max_results=5, include_domains=None):
        calls.append(q)
        raise search.SearchUnavailable("Tavily web search unavailable (Error 401).", repeat=len(calls) > 1)

    class Fetcher:
        def fetch_page(self, url):
            raise graph.FetchError("offline")

        def sitemaps_from_robots(self, root):
            return []

        def get(self, url, timeout=None):
            raise graph.FetchError("offline")

    monkeypatch.setattr(graph, "web_search", unavailable)
    monkeypatch.setattr(graph, "_fetcher", lambda scope: Fetcher())
    out = graph.discover({"target": {"name": "X University", "website": "https://www.x.edu/"}, "max_pages": 4})
    assert len(calls) == 1
    assert sum("Tavily" in e for e in out["errors"]) == 1
    assert any("web search unavailable" in line for line in out["log"])


def test_error_list_shows_repeats_once_with_a_count():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "src" / "app.py").read_text(encoding="utf-8")
    start, end = src.index("def error_lines("), src.index("def show_run_log(")
    ns: dict = {}
    exec(src[start:end], ns)
    assert ns["error_lines"](["a", "b", "a", "a"]) == ["a (×3)", "b"]
    assert ns["error_lines"]([]) == []
