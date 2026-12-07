"""LLM factory: Groq models through LangChain, with model fallback and structured output."""

from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from pydantic import BaseModel

from .config import SETTINGS, require_keys

T = TypeVar("T", bound=BaseModel)


@lru_cache(maxsize=4)
def _chat(model: str) -> ChatGroq:
    require_keys()
    return ChatGroq(model=model, temperature=0, max_retries=3, timeout=90)


def structured(schema: type[T]) -> Runnable:
    """Return a runnable that yields a validated `schema` instance.

    The primary model is tried first; on any API error (rate limit, outage,
    malformed tool call) LangChain transparently retries with the fallback model.
    """
    primary = _chat(SETTINGS.primary_model).with_structured_output(schema, method="function_calling")
    fallback = _chat(SETTINGS.fallback_model).with_structured_output(schema, method="function_calling")
    return primary.with_fallbacks([fallback])
