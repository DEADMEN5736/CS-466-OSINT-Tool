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


TOO_LARGE = ("Request too large for model `reserve/model` in organization `org_x` service tier `on_demand` on "
             "tokens per minute (TPM): Limit 2000, Requested 2721, please reduce your message size")


def test_parse_and_learn_model_limits(monkeypatch):
    assert llm._parse_model_tpm("a/b=2000, c=6000,bad, d=x") == {"a/b": 2000, "c": 6000}
    monkeypatch.setattr(llm, "MODEL_TPM", {})
    monkeypatch.setattr(llm, "_budgets", {})
    assert llm._budget("reserve/model").per_minute == llm.TOKENS_PER_MINUTE
    assert llm.learn_limit("reserve/model", TOO_LARGE) == 2000
    assert llm._budget("reserve/model").per_minute == 1800       # existing budget shrinks to the real cap
    assert llm.fits("reserve/model", 1999) and not llm.fits("reserve/model", 2721)
    assert llm.fits("ollama:x", 10**6) and llm.fits("unknown/model", 10**6)
    assert llm.learn_limit("m", "some other error") is None


def test_too_large_model_is_skipped_after_one_413(monkeypatch):
    calls = []
    daily = _fake_groq_error(groq.RateLimitError, 429, "Rate limit reached ... tokens per day (TPD)")
    big = _fake_groq_error(groq.APIStatusError, 413, TOO_LARGE)
    errors = {(llm.SETTINGS.primary_model, "function_calling"): daily,
              (llm.SETTINGS.fallback_model, "function_calling"): daily,
              (llm.SETTINGS.fallback_model, "json_schema"): daily,
              ("reserve/model", "function_calling"): big}
    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: _fake_chat_factory(calls, errors)(model))
    monkeypatch.setattr(llm, "_budgets", {})
    monkeypatch.setattr(llm, "_exhausted", {})
    monkeypatch.setattr(llm, "MODEL_TPM", {})
    monkeypatch.setattr(llm, "RESERVE_MODELS", ["reserve/model"])
    monkeypatch.setattr(llm, "local_status", lambda: (True, "local"))
    monkeypatch.setattr(llm, "LOCAL_MODEL", "q")
    llm.USAGE.reset()
    long_prompt = "x" * 12000                                     # ~3,000+ tokens: over the reserve cap
    assert llm.invoke_structured(TargetCompany, long_prompt).name == "ollama:q"
    assert ("reserve/model", "function_calling") in calls and llm.USAGE.too_large == 1
    calls.clear()
    assert llm.invoke_structured(TargetCompany, long_prompt + "y").name == "ollama:q"
    assert all(m != "reserve/model" for m, _ in calls)           # learned: not even tried the second time
    del errors[("reserve/model", "function_calling")]              # (the fake would refuse any size)
    assert llm.invoke_structured(TargetCompany, "short").name == "reserve/model"   # small prompts still fit


def test_usage_reports_wall_clock_waits_and_limits_by_model():
    u = llm.Usage()
    u.add_wait(100.0, 60.0)    # three parallel calls waiting on the same minute
    u.add_wait(110.0, 55.0)
    u.add_wait(120.0, 30.0)
    u.add_wait(300.0, 10.0)    # a separate wait later
    assert u.wall_wait() == 75.0 and u.waited == 155.0
    u.note_limit("openai/gpt-oss-120b", "per-day")
    u.note_limit("openai/gpt-oss-safeguard-20b", "too large")
    u.note_limit("openai/gpt-oss-safeguard-20b", "too large")
    text = u.describe()
    assert "75s waiting for rate limits (155s summed over parallel calls)" in text
    assert "limits hit: gpt-oss-120b per-day x1, gpt-oss-safeguard-20b too large x2" in text
    u.reset()
    assert u.wall_wait() == 0 and "limits hit" not in u.describe() and "summed" not in u.describe()


def test_no_llm_mode_never_calls_a_model(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: _fake_chat_factory(calls)(model))
    monkeypatch.setattr(llm, "NO_LLM", True)
    for call in (lambda: llm.invoke_structured(TargetCompany, "p"),
                 lambda: llm.invoke_on_model(TargetCompany, "p", "m")):
        try:
            call()
        except llm.LLMDisabled:
            pass
        else:
            raise AssertionError("expected LLMDisabled")
    assert calls == []


def test_no_llm_mode_needs_website_but_no_groq_key(monkeypatch):
    from osint import config, graph

    monkeypatch.setattr(llm, "NO_LLM", True)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("TAVILY_API_KEY", "t")
    config.require_keys(need_llm=False)                                   # no Groq key: fine
    ok = graph.validate_input({"website": "https://www.x.edu", "authorized": True})
    assert ok["status"] == "ok"
    bad = graph.validate_input({"company_name": "X College", "authorized": True})
    assert bad["status"] == "failed" and "No-LLM mode needs the in-scope website" in bad["errors"][0]


def test_retry_hint_with_hours():
    assert llm.retry_after_seconds("Please try again in 1h33m7.5s. Need more tokens?") == 3600 + 33 * 60 + 7.5
    assert llm.retry_after_seconds("Please try again in 2h0m0s") == 7200
    assert llm.retry_after_seconds("Please try again in 6m54s") == 414


def test_daily_quota_mark_expires_when_groq_says_so(monkeypatch):
    calls = []
    now = [1_000_000.0]
    monkeypatch.setattr(llm.time, "time", lambda: now[0])
    monkeypatch.setattr(llm.cancel, "sleep", lambda s: None)
    daily = _fake_groq_error(groq.RateLimitError, 429, "Rate limit reached on tokens per day (TPD): Limit "
                                                        "200000, Used 199999. Please try again in 1h2m0s.")
    errors = {(llm.SETTINGS.primary_model, "function_calling"): daily}
    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: _fake_chat_factory(calls, errors)(model))
    monkeypatch.setattr(llm, "_budgets", {})
    monkeypatch.setattr(llm, "_exhausted", {})
    monkeypatch.setattr(llm, "RESERVE_MODELS", [])
    monkeypatch.setattr(llm, "local_status", lambda: (False, "off"))
    assert llm.invoke_structured(TargetCompany, "a").name == llm.SETTINGS.fallback_model
    assert llm._exhausted[llm.SETTINGS.primary_model] == now[0] + 3720
    calls.clear()
    now[0] += 3600                                        # still inside the quota window: skipped
    llm.invoke_structured(TargetCompany, "b")
    assert all(m != llm.SETTINGS.primary_model for m, _ in calls)
    errors.clear()
    calls.clear()
    now[0] += 200                                         # past Groq's hint: the primary model is back
    assert llm.invoke_structured(TargetCompany, "c").name == llm.SETTINGS.primary_model
    assert llm.SETTINGS.primary_model not in llm._exhausted


def test_all_models_out_of_quota_says_when_one_is_back(monkeypatch):
    import pytest

    now = [5_000.0]
    monkeypatch.setattr(llm.time, "time", lambda: now[0])
    monkeypatch.setattr(llm, "RESERVE_MODELS", [])
    monkeypatch.setattr(llm, "local_status", lambda: (False, "off"))
    monkeypatch.setattr(llm, "_exhausted", {llm.SETTINGS.primary_model: now[0] + 4000,
                                            llm.SETTINGS.fallback_model: now[0] + 300})
    with pytest.raises(llm.LLMError, match="available again in about 5 min"):
        llm.invoke_structured(TargetCompany, "x")
    assert llm._human_wait(4000) == "1 h 7 min" and llm._human_wait(20) == "a minute"
