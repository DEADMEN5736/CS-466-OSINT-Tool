"""Each part asks only for the API key it uses: no-LLM runs work without a Groq key, saved-index Q&A
without any key."""

import pytest
from langchain_core.documents import Document

from osint import graph, llm, rag
from osint.config import ConfigError, require_keys
from osint.tools import search
from test_graph_e2e import offline  # noqa: F401  (fixture)


class FakeTavily:
    def __init__(self, max_results=5, include_domains=None):
        self.include_domains = include_domains

    def invoke(self, args):
        return {"results": [{"title": "X University", "url": "https://www.x.edu/", "content": "Official site"}]}


def test_require_keys_asks_only_for_what_is_used(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("TAVILY_API_KEY", "t")
    require_keys(need_llm=False)
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        require_keys()
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("TAVILY_API_KEY")
    require_keys(need_search=False)


def test_web_search_needs_only_the_tavily_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("TAVILY_API_KEY", "t")
    monkeypatch.setattr(search, "TavilySearch", FakeTavily)
    assert search.web_search("X University official website")[0]["url"] == "https://www.x.edu/"


def test_missing_tavily_key_is_a_search_error_not_a_crash(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(search.SearchError, match="TAVILY_API_KEY"):
        search.web_search("anything")


def test_model_client_needs_only_the_groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    llm._chat.cache_clear()
    try:
        assert llm._chat("openai/gpt-oss-20b") is not None
    finally:
        llm._chat.cache_clear()


def test_saved_index_qa_without_groq_key_answers_search_only(monkeypatch):
    monkeypatch.setattr(llm, "NO_LLM", False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(rag, "_load", lambda d: (None, {"target": {"name": "X"}, "employees": [], "role_contacts": []}))
    monkeypatch.setattr(rag, "search", lambda index_dir, q, k=4: [
        Document(page_content="Passwords are reset at the Service Desk.", metadata={"source": "u"})])
    qa = rag.ReconQA("idx")
    assert qa.agent is None
    answer = qa.ask("How are passwords reset?")["answer"]
    assert "GROQ_API_KEY" in answer and "Service Desk" in answer


def test_no_llm_run_works_without_a_groq_key(offline, monkeypatch):
    """The bug: discover's web search demanded the Groq key and the whole no-LLM run crashed."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(llm, "NO_LLM", True)
    monkeypatch.setattr(search, "TavilySearch", FakeTavily)
    monkeypatch.setattr(graph, "web_search", search.web_search)   # the real tool, not the fixture's fake
    state = graph.initial_state(None, None, authorized=True, max_pages=4, website="https://www.x.edu/")
    final = graph.build_graph().invoke(state)
    assert final["status"] != "failed", final["errors"]
    assert not any("GROQ_API_KEY" in e for e in final["errors"])
    assert final["report_path"]
