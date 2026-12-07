"""LLM access: Groq models through LangChain, with rate-limit-aware calls and model fallback.

Groq's free tier allows ~8k tokens per minute *per model*. The recon graph runs two branches
in parallel, so naive calls quickly hit HTTP 429 and lose pages. `invoke_structured` therefore:
  1. estimates the request size and waits for room in a per-model sliding-window token budget,
  2. on a 429, sleeps for the server's "try again in Xs" hint and retries,
  3. falls back to the second model if the first keeps failing,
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

from .config import SETTINGS, require_keys

T = TypeVar("T", bound=BaseModel)

TOKENS_PER_MINUTE = int(os.getenv("OSINT_TPM", "7000"))  # stay a little under Groq's 8k free-tier cap
EXPECTED_OUTPUT_TOKENS = 700


class LLMError(RuntimeError):
    pass


@lru_cache(maxsize=8)
def _chat(model: str, max_retries: int = 2) -> ChatGroq:
    require_keys()
    return ChatGroq(model=model, temperature=0, max_retries=max_retries, timeout=90)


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
            time.sleep(sleep_for)
            waited += sleep_for


_budgets: dict[str, TokenBudget] = {}
_budget_lock = threading.Lock()


def _budget(model: str) -> TokenBudget:
    with _budget_lock:
        return _budgets.setdefault(model, TokenBudget(TOKENS_PER_MINUTE))


def estimate_tokens(text: str) -> int:
    # ~4 chars per token for English, plus tool-schema overhead and expected output
    return len(text) // 4 + 300 + EXPECTED_OUTPUT_TOKENS


def retry_after_seconds(message: str, default: float = 10.0) -> float:
    """Parse Groq's 'Please try again in 1m2.5s' / 'in 7.66s' / 'in 450ms' hints."""
    m = re.search(r"try again in (?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?", message)
    if not m or not any(m.groups()):
        return default
    mins, secs, ms = m.groups()
    return int(mins or 0) * 60 + float(secs or 0) + float(ms or 0) / 1000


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
            self.failures = 0

    def add(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, getattr(self, k) + v)

    def describe(self) -> str:
        return (f"LLM usage: {self.calls} calls, ~{self.tokens:,} tokens, {self.waited:.0f}s waiting for rate limits, "
                f"{self.rate_limited} 429 retries, {self.fallbacks} fallbacks, {self.failures} failures.")


USAGE = Usage()


def invoke_structured(schema: type[T], prompt: str, attempts_per_model: int = 3) -> T:
    """Rate-limit-aware structured call with retry + model fallback. Raises LLMError."""
    import groq

    est = estimate_tokens(prompt)
    last_err: Exception | None = None
    for i, model in enumerate((SETTINGS.primary_model, SETTINGS.fallback_model)):
        if i:
            USAGE.add(fallbacks=1)
        runnable = _chat(model, 0).with_structured_output(schema, method="function_calling")
        for _ in range(attempts_per_model):
            USAGE.add(waited=_budget(model).acquire(est))
            try:
                result = runnable.invoke(prompt)
                USAGE.add(calls=1, tokens=est)
                if result is None:
                    raise LLMError("model returned no structured output")
                return result
            except groq.RateLimitError as e:
                last_err = e
                wait = min(retry_after_seconds(str(e)), 65)
                USAGE.add(rate_limited=1, waited=wait)
                time.sleep(wait)
            except groq.APIStatusError as e:
                last_err = e
                if e.status_code == 413:  # request larger than the model allows - no point retrying
                    break
                time.sleep(2)
            except (groq.APIConnectionError, groq.APITimeoutError) as e:
                last_err = e
                time.sleep(3)
            except Exception as e:  # malformed tool call / validation error: try once more, then fall back
                last_err = e
                break
    USAGE.add(failures=1)
    raise LLMError(f"All models failed: {last_err}")
