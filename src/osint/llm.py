"""LLM access: Groq models through LangChain, with rate-limit-aware calls and model fallback.

Groq's free tier allows ~8k tokens per minute *per model*. The recon graph runs two branches
in parallel, so naive calls quickly hit HTTP 429 and lose pages. `invoke_structured` therefore:
  1. estimates the request size and waits for room in a per-model sliding-window token budget,
  2. on a 429, sleeps for the server's "try again in Xs" hint and retries,
  3. falls back to the second model if the first keeps failing, then to optional *reserve*
     models (separate Groq quotas, lower extraction quality), and finally to an optional local
     model served by Ollama (no quota at all, slower) so a demo never stalls on quotas,
  4. records usage statistics (calls, estimated tokens, time spent waiting).
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import deque
from functools import lru_cache
from typing import TypeVar

from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from pydantic import BaseModel

from . import cancel
from .config import SETTINGS, require_keys

T = TypeVar("T", bound=BaseModel)

TOKENS_PER_MINUTE = int(os.getenv("OSINT_TPM", "7000"))  # stay a little under Groq's 8k free-tier cap
SPILLOVER_AFTER = float(os.getenv("OSINT_SPILLOVER_SECONDS", "8"))  # use the fallback model rather than wait longer
# Reserve models: their own Groq quotas, used when the main two are exhausted/failing, or when
# every main model would make us wait longer than RESERVE_AFTER seconds. Empty string disables.
RESERVE_MODELS = [m.strip() for m in os.getenv("OSINT_RESERVE_MODELS", "openai/gpt-oss-safeguard-20b").split(",") if m.strip()]
RESERVE_AFTER = float(os.getenv("OSINT_RESERVE_SECONDS", "30"))


def _parse_model_tpm(value: str) -> dict[str, int]:
    """'openai/gpt-oss-safeguard-20b=2000, other=6000' -> {model: tokens per minute}."""
    out = {}
    for item in value.split(","):
        model, _, n = item.strip().rpartition("=")
        if model and n.strip().isdigit():
            out[model.strip()] = int(n)
    return out


# Per-model tokens-per-minute caps. Groq's free tier differs per model (the reserve model allows only
# 2,000), and a request larger than the cap is refused outright with HTTP 413, so the cap also limits the
# size of one request. Seeded from OSINT_MODEL_TPM and learned from 413 responses at run time.
MODEL_TPM: dict[str, int] = _parse_model_tpm(os.getenv("OSINT_MODEL_TPM", ""))
# Optional local model (Ollama), tried after every Groq model, e.g. OSINT_LOCAL_MODEL=qwen2.5:7b.
# Needs Ollama running and `pip install langchain-ollama`; silently skipped otherwise.
LOCAL_MODEL = os.getenv("OSINT_LOCAL_MODEL", "").strip()
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
LOCAL_PREFIX = "ollama:"
EXPECTED_OUTPUT_TOKENS = 700
# gpt-oss models "think" before answering; reasoning tokens count against Groq's limits.
# "low" cut reasoning tokens ~95% on extraction tasks with identical results in testing.
REASONING_EFFORT = os.getenv("OSINT_REASONING_EFFORT", "low")


class LLMError(RuntimeError):
    pass


class LLMDisabled(LLMError):
    """No-LLM mode: the call was not made (not a failure worth reporting)."""


# No-LLM mode (OSINT_NO_LLM=1, --no-llm, or the UI switch): structured calls are never sent; answers
# already in the LLM cache are still used, and every node falls back to its deterministic reading.
NO_LLM = os.getenv("OSINT_NO_LLM", "0").strip().lower() in ("1", "true", "yes")


@lru_cache(maxsize=1)
def local_status() -> tuple[bool, str]:
    """(usable, reason) for the optional Ollama model; checked once per process."""
    if not LOCAL_MODEL:
        return False, "not configured (set OSINT_LOCAL_MODEL)"
    try:
        import langchain_ollama  # noqa: F401
    except ImportError:
        return False, "langchain-ollama is not installed"
    import requests

    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).json().get("models", [])
    except Exception:
        return False, f"Ollama is not reachable at {OLLAMA_URL}"
    names = {t.get("name", "") for t in tags} | {t.get("name", "").split(":")[0] for t in tags}
    if LOCAL_MODEL not in names:
        return False, f"model {LOCAL_MODEL!r} is not pulled (run: ollama pull {LOCAL_MODEL})"
    return True, f"{LOCAL_MODEL} via Ollama"


@lru_cache(maxsize=8)
def _chat(model: str, max_retries: int = 2):
    if model.startswith(LOCAL_PREFIX):
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model[len(LOCAL_PREFIX):], base_url=OLLAMA_URL, temperature=0)
    require_keys(need_search=False)  # a model needs the Groq key, not the search key
    kw = {"reasoning_effort": REASONING_EFFORT} if "gpt-oss" in model and REASONING_EFFORT else {}
    return ChatGroq(model=model, temperature=0, max_retries=max_retries, timeout=90, **kw)


# Models whose *daily* quota is exhausted -> the time (epoch seconds) they may be tried again. They are
# skipped instead of slept on. Groq says when the quota frees up ("Please try again in 1h12m5s"); the
# Streamlit app runs for days, so a model must come back after that instead of staying off until a restart.
_exhausted: dict[str, float] = {}
DAILY_RETRY_DEFAULT = 3600.0  # when the 429 gives no hint


def is_daily_limit(message: str) -> bool:
    return "tokens per day" in message or "(TPD)" in message or "requests per day" in message or "(RPD)" in message


def mark_exhausted(model: str, message: str) -> float:
    """Skip `model` until its daily quota frees up, as the 429 message says. Returns the seconds."""
    seconds = retry_after_seconds(message, DAILY_RETRY_DEFAULT)
    _exhausted[model] = time.time() + seconds
    return seconds


def is_exhausted(model: str) -> bool:
    """True while `model`'s daily quota is used up; forgets the mark once the retry time has passed."""
    until = _exhausted.get(model)
    if until is None:
        return False
    if time.time() >= until:
        _exhausted.pop(model, None)
        return False
    return True


def exhausted_models() -> dict[str, float]:
    """{model: seconds until it may be tried again} for every model that is still out of daily quota."""
    now = time.time()
    return {m: until - now for m, until in list(_exhausted.items()) if is_exhausted(m)}


def structured(schema: type[T]) -> Runnable:
    """Plain LangChain runnable (primary with fallback). Kept for simple/one-off use."""
    primary = _chat(SETTINGS.primary_model).with_structured_output(schema, method="function_calling")
    fallback = _chat(SETTINGS.fallback_model).with_structured_output(schema, method="function_calling")
    return primary.with_fallbacks([fallback])


# ----------------------------------------------------------------------------- budget

class TokenBudget:
    """Thread-safe sliding-window (60 s) token budget for one model."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.events: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()

    def wait_time(self, tokens: int) -> float:
        """Seconds until `tokens` would fit, without reserving anything."""
        tokens = min(tokens, self.per_minute)
        with self.lock:
            now = time.monotonic()
            live = [(t, n) for t, n in self.events if now - t < 60]
            used = sum(n for _, n in live)
            if used + tokens <= self.per_minute or not live:
                return 0.0
            # drop oldest events until enough budget frees up
            for t, n in live:
                used -= n
                if used + tokens <= self.per_minute:
                    return max(0.0, 60 - (now - t))
            return 60.0

    def record(self, tokens: int) -> None:
        """Account for extra tokens actually used beyond the estimate (e.g. reasoning tokens)."""
        if tokens > 0:
            with self.lock:
                self.events.append((time.monotonic(), tokens))

    def refund(self, tokens: int) -> None:
        """Undo the latest reservation of `tokens` (the request was refused and used no quota)."""
        tokens = min(tokens, self.per_minute)
        with self.lock:
            for i in range(len(self.events) - 1, -1, -1):
                if self.events[i][1] == tokens:
                    del self.events[i]
                    return

    def acquire(self, tokens: int) -> float:
        """Block until `tokens` fit in the window; returns seconds waited."""
        tokens = min(tokens, self.per_minute)
        waited = 0.0
        while True:
            with self.lock:
                now = time.monotonic()
                while self.events and now - self.events[0][0] >= 60:
                    self.events.popleft()
                used = sum(t for _, t in self.events)
                if used + tokens <= self.per_minute or not self.events:
                    self.events.append((now, tokens))
                    return waited
                sleep_for = 60 - (now - self.events[0][0]) + 0.05
            cancel.sleep(sleep_for)
            waited += sleep_for


# Concurrent LLM calls per node. Each model has its own token budget, so with 2+ workers a page waiting
# on the primary model's budget spills over to the fallback model instead of idling. 1 = sequential.
LLM_WORKERS = max(1, int(os.getenv("OSINT_LLM_WORKERS", "3")))

_budgets: dict[str, TokenBudget] = {}
_budget_lock = threading.Lock()


def _budget(model: str) -> TokenBudget:
    with _budget_lock:  # a local model has no rate limit
        if model.startswith(LOCAL_PREFIX):
            limit = 10**9
        else:
            limit = min(TOKENS_PER_MINUTE, int(MODEL_TPM[model] * 0.9)) if model in MODEL_TPM else TOKENS_PER_MINUTE
        return _budgets.setdefault(model, TokenBudget(limit))


def fits(model: str, est: int) -> bool:
    """False when one request of `est` tokens is larger than the model's per-minute cap (Groq answers 413)."""
    return model.startswith(LOCAL_PREFIX) or model not in MODEL_TPM or est <= MODEL_TPM[model]


def learn_limit(model: str, message: str) -> int | None:
    """Remember a model's real TPM cap from a 413 'Request too large ... Limit 2000, Requested 2721'."""
    m = re.search(r"\(TPM\): Limit (\d+)", message) or re.search(r"Limit (\d+), Requested", message)
    if not m:
        return None
    limit = int(m.group(1))
    with _budget_lock:
        MODEL_TPM[model] = limit
        if model in _budgets:
            _budgets[model].per_minute = min(_budgets[model].per_minute, int(limit * 0.9))
    return limit


def estimate_tokens(text: str) -> int:
    # ~4 chars per token for English, plus tool-schema overhead and expected output
    return len(text) // 4 + 300 + EXPECTED_OUTPUT_TOKENS


def retry_after_seconds(message: str, default: float = 10.0) -> float:
    """Parse Groq's 'Please try again in 1h33m7.1s' / 'in 1m2.5s' / 'in 7.66s' / 'in 450ms' hints."""
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?", message)
    if not m or not any(m.groups()):
        return default
    hours, mins, secs, ms = m.groups()
    return int(hours or 0) * 3600 + int(mins or 0) * 60 + float(secs or 0) + float(ms or 0) / 1000


def _human_wait(seconds: float) -> str:
    """4000 -> '1 h 7 min', 300 -> '5 min', 20 -> 'a minute'."""
    minutes = round(seconds / 60)
    if minutes < 2:
        return "a minute"
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


# ----------------------------------------------------------------------------- usage stats

class Usage:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with getattr(self, "lock", threading.Lock()):
            self.calls = 0
            self.tokens = 0
            self.waited = 0.0
            self.rate_limited = 0
            self.fallbacks = 0
            self.spillovers = 0
            self.failures = 0
            self.cached = 0
            self.local_calls = 0
            self.too_large = 0
            self.limits: dict[tuple[str, str], int] = {}  # (model, 'per-day'|'per-minute'|'too large') -> hits
            self.waits: list[tuple[float, float]] = []    # (start, end) monotonic, to report wall-clock waiting

    def add(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, getattr(self, k) + v)

    def note_limit(self, model: str, kind: str) -> None:
        with self.lock:
            self.limits[(model, kind)] = self.limits.get((model, kind), 0) + 1

    def add_wait(self, start: float, seconds: float) -> None:
        """A rate-limit wait; parallel calls' waits overlap, so they are kept as intervals."""
        if seconds > 0:
            with self.lock:
                self.waited += seconds
                self.waits.append((start, start + seconds))

    def wall_wait(self) -> float:
        """Seconds during which at least one call was waiting (the union of the wait intervals)."""
        with self.lock:
            spans = sorted(self.waits)
        total, cur_start, cur_end = 0.0, None, None
        for a, b in spans:
            if cur_end is None or a > cur_end:
                if cur_end is not None:
                    total += cur_end - cur_start
                cur_start, cur_end = a, b
            else:
                cur_end = max(cur_end, b)
        return total + ((cur_end - cur_start) if cur_end is not None else 0.0)

    def describe_limits(self) -> str:
        """'gpt-oss-120b per-day x1, gpt-oss-safeguard-20b too large x3' (empty when no limit was hit)."""
        with self.lock:
            items = sorted(self.limits.items())
        return ", ".join(f"{m.split('/')[-1]} {k} x{n}" for (m, k), n in items)

    def describe(self) -> str:
        wall = self.wall_wait()
        wait = (f"{wall:.0f}s waiting for rate limits" + (f" ({self.waited:.0f}s summed over parallel calls)"
                                                          if self.waited - wall > 1 else ""))
        limits = self.describe_limits()
        return (f"LLM usage: {self.calls} calls, ~{self.tokens:,} tokens, {wait}, "
                f"{self.rate_limited} 429 retries, {self.spillovers} spillovers to the fallback model, "
                f"{self.fallbacks} fallbacks, {self.failures} failures"
                + (f", {self.cached} answers reused from the LLM cache" if self.cached else "")
                + (f", {self.local_calls} answered by the local model" if self.local_calls else "")
                + (f"; limits hit: {limits}" if limits else "") + ".")


USAGE = Usage()

# ----------------------------------------------------------------------------- response cache
# A repeat run against the same target sends byte-identical prompts (page text comes from the
# HTTP cache), so successful structured answers are reused instead of spending quota and
# rate-limit waits again. Keyed by schema (incl. its JSON schema) + prompt; 0 disables.
CACHE_HOURS = float(os.getenv("OSINT_LLM_CACHE_HOURS", "24"))


def _cache_file(schema: type[BaseModel], prompt: str):
    import hashlib
    import json

    spec = json.dumps(schema.model_json_schema(), sort_keys=True)
    key = hashlib.sha1(f"{schema.__name__}|{spec}|{prompt}".encode("utf-8")).hexdigest()
    return SETTINGS.output_dir / "cache" / "llm" / key[:2] / f"{key}.json"


def _cache_get(schema: type[T], prompt: str) -> T | None:
    if CACHE_HOURS <= 0:
        return None
    path = _cache_file(schema, prompt)
    try:
        if time.time() - path.stat().st_mtime > CACHE_HOURS * 3600:
            return None
        return schema.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cache_put(prompt: str, result: BaseModel) -> None:
    if CACHE_HOURS <= 0:
        return
    path = _cache_file(type(result), prompt)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.model_dump_json(), encoding="utf-8")
    except OSError:
        pass


def agent_fallbacks() -> list[str]:
    """Fallback chat models for the Q&A agent, in order: Groq fallback, then the local model if usable."""
    out = [SETTINGS.fallback_model]
    if local_status()[0]:
        out.append(LOCAL_PREFIX + LOCAL_MODEL)
    return out


def _attempts() -> list[tuple[str, str]]:
    """(model, structured-output method) in the order to try them."""
    p, f = SETTINGS.primary_model, SETTINGS.fallback_model
    order = [(p, "function_calling"), (f, "function_calling"), (f, "json_schema")]
    order += [(m, "function_calling") for m in RESERVE_MODELS if m not in (p, f)]
    if local_status()[0]:
        order.append((LOCAL_PREFIX + LOCAL_MODEL, "json_schema"))
    return [(m, meth) for m, meth in order if not is_exhausted(m)]


def _plan(attempts: list[tuple[str, str]], est: int) -> tuple[list[tuple[str, str]], bool]:
    """Reorder attempts to avoid idling: returns (attempts, spilled).

    * If the first main model would wait > SPILLOVER_AFTER and the other main model has room, swap them.
    * If every main model would wait > RESERVE_AFTER and a reserve model has room, try it first.
    """
    local = [a for a in attempts if a[0].startswith(LOCAL_PREFIX)]
    attempts = [a for a in attempts if a not in local]
    main = [a for a in attempts if a[0] not in RESERVE_MODELS]
    reserve = [a for a in attempts if a[0] in RESERVE_MODELS]
    spilled = False
    if (len(main) > 1 and main[0][0] != main[1][0]
            and _budget(main[0][0]).wait_time(est) > SPILLOVER_AFTER
            and _budget(main[1][0]).wait_time(est) == 0):
        main[0], main[1] = main[1], main[0]
        spilled = True
    if main and reserve and min(_budget(m).wait_time(est) for m, _ in main) > RESERVE_AFTER:
        free = [a for a in reserve if _budget(a[0]).wait_time(est) == 0]
        if free:
            return free + main + [a for a in reserve if a not in free] + local, True
    return main + reserve + local, spilled


def invoke_on_model(schema: type[T], prompt: str, model: str, retries_on_429: int = 3) -> T:
    """One specific model, no fallback (for model comparisons). Rate-limit aware and cached."""
    import groq

    cancel.check()

    cached = _cache_get(schema, f"{model}|{prompt}")
    if cached is not None:
        USAGE.add(cached=1)
        return cached
    if NO_LLM:
        raise LLMDisabled("no-LLM mode")
    est = estimate_tokens(prompt)
    method = "json_schema" if model.startswith(LOCAL_PREFIX) else "function_calling"
    runnable = _chat(model, 0).with_structured_output(schema, method=method, include_raw=True)
    last: Exception | None = None
    for _ in range(retries_on_429 + 1):
        t0 = time.monotonic()
        USAGE.add_wait(t0, _budget(model).acquire(est))
        try:
            out = cancel.run(runnable.invoke, prompt)
        except groq.RateLimitError as e:
            last = e
            if is_daily_limit(str(e)):
                break
            cancel.sleep(min(retry_after_seconds(str(e)), 65))
            continue
        usage = getattr(out.get("raw"), "usage_metadata", None) or {}
        _budget(model).record((usage.get("total_tokens") or est) - est)
        USAGE.add(calls=1, tokens=usage.get("total_tokens") or est)
        if out.get("parsed") is None:
            raise LLMError(f"{model} returned no structured output: {out.get('parsing_error')}")
        _cache_put(f"{model}|{prompt}", out["parsed"])
        return out["parsed"]
    raise LLMError(f"{model} failed: {last}")


def invoke_structured(schema: type[T], prompt: str, retries_on_429: int = 2) -> T:
    """Rate-limit-aware structured call with retry + model fallback. Raises LLMError.

    Failure handling per attempt:
      * 429 per-minute limit   -> sleep for the server's retry hint, retry the same attempt
      * 429 per-day limit      -> mark the model exhausted, move on immediately (no sleeping)
      * 400 bad tool call/JSON -> move on immediately to the next model / method
      * 413 request too large  -> move on
    """
    import groq

    cancel.check()  # a stopped run makes no more LLM calls (waits below end early too)

    cached = _cache_get(schema, prompt)
    if cached is not None:
        USAGE.add(cached=1)
        return cached
    if NO_LLM:
        raise LLMDisabled("no-LLM mode")
    est = estimate_tokens(prompt)
    attempts = _attempts()
    if not attempts:
        waits = exhausted_models()
        soonest = min(waits.values()) if waits else 0
        raise LLMError("All models have exhausted their daily token quota"
                       + (f"; the first is available again in about {_human_wait(soonest)}." if soonest else "."))
    attempts = [a for a in attempts if fits(a[0], est)] or attempts  # if none fit, let the API say why
    # Spillover: each Groq model has its own token budget, so prefer one with room over idling.
    attempts, spilled = _plan(attempts, est)
    if spilled:
        USAGE.add(spillovers=1)
    last_err: Exception | None = None
    for i, (model, method) in enumerate(attempts):
        if is_exhausted(model):
            continue
        if i:
            USAGE.add(fallbacks=1)
        runnable = _chat(model, 0).with_structured_output(schema, method=method, include_raw=True)
        for _ in range(retries_on_429 + 1):
            t0 = time.monotonic()
            USAGE.add_wait(t0, _budget(model).acquire(est))
            try:
                out = cancel.run(runnable.invoke, prompt)
            except groq.RateLimitError as e:
                last_err = e
                if is_daily_limit(str(e)):
                    mark_exhausted(model, str(e))
                    USAGE.add(rate_limited=1)
                    USAGE.note_limit(model, "per-day")
                    break
                wait = min(retry_after_seconds(str(e)), 65)
                USAGE.add(rate_limited=1)
                USAGE.note_limit(model, "per-minute")
                USAGE.add_wait(time.monotonic(), wait)
                cancel.sleep(wait)
                continue
            except groq.APIStatusError as e:  # 400 malformed tool call, 413 too large, 5xx
                last_err = e
                if e.status_code == 413:
                    _budget(model).refund(est)  # refused before any tokens were used
                    USAGE.note_limit(model, "too large")
                    if learn_limit(model, str(e)):
                        USAGE.add(too_large=1)
                    break
                if e.status_code >= 500:
                    cancel.sleep(2)
                    continue
                break
            except (groq.APIConnectionError, groq.APITimeoutError) as e:
                last_err = e
                cancel.sleep(3)
                continue
            except Exception as e:
                last_err = e
                break
            usage = getattr(out.get("raw"), "usage_metadata", None) or {}
            actual = usage.get("total_tokens") or est
            _budget(model).record(actual - est)
            USAGE.add(calls=1, tokens=actual, local_calls=int(model.startswith(LOCAL_PREFIX)))
            if out.get("parsed") is None:
                last_err = out.get("parsing_error") or LLMError("model returned no structured output")
                break
            _cache_put(prompt, out["parsed"])
            return out["parsed"]
    USAGE.add(failures=1)
    raise LLMError(f"All models failed: {last_err}")
