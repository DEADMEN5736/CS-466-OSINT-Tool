"""Optional local (Ollama) fallback model."""

import groq

from osint import llm
from osint.models import TargetCompany
from test_offline import _fake_chat_factory, _fake_groq_error


def test_local_status_explains_why_it_is_off(monkeypatch):
    monkeypatch.setattr(llm, "LOCAL_MODEL", "")
    llm.local_status.cache_clear()
    assert llm.local_status() == (False, "not configured (set OSINT_LOCAL_MODEL)")
    monkeypatch.setattr(llm, "LOCAL_MODEL", "qwen2.5:7b")
    monkeypatch.setattr(llm, "OLLAMA_URL", "http://127.0.0.1:9")    # nothing listens there
    llm.local_status.cache_clear()
    ok, why = llm.local_status()
    assert not ok and ("not installed" in why or "not reachable" in why)
    llm.local_status.cache_clear()


def test_local_model_is_tried_after_every_groq_model(monkeypatch):
    calls = []
    daily = _fake_groq_error(groq.RateLimitError, 429, "Rate limit reached ... tokens per day (TPD)")
    errors = {(llm.SETTINGS.primary_model, "function_calling"): daily,
              (llm.SETTINGS.fallback_model, "function_calling"): daily,
              ("reserve/model", "function_calling"): daily}
    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: _fake_chat_factory(calls, errors)(model))
    monkeypatch.setattr(llm, "_budgets", {})
    monkeypatch.setattr(llm, "_exhausted", {})
    monkeypatch.setattr(llm, "RESERVE_MODELS", ["reserve/model"])
    monkeypatch.setattr(llm, "LOCAL_MODEL", "qwen2.5:7b")
    monkeypatch.setattr(llm, "local_status", lambda: (True, "qwen2.5:7b via Ollama"))
    llm.USAGE.reset()
    assert llm.invoke_structured(TargetCompany, "a").name == "ollama:qwen2.5:7b"
    assert calls[-1] == ("ollama:qwen2.5:7b", "json_schema")
    assert llm.USAGE.local_calls == 1 and "answered by the local model" in llm.USAGE.describe()
    assert llm.agent_fallbacks() == [llm.SETTINGS.fallback_model, "ollama:qwen2.5:7b"]


def test_local_model_has_no_rate_limit(monkeypatch):
    monkeypatch.setattr(llm, "_budgets", {})
    assert llm._budget("ollama:x").per_minute > 10**8
    assert llm._budget(llm.SETTINGS.primary_model).per_minute == llm.TOKENS_PER_MINUTE
