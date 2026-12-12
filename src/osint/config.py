"""Central configuration, loaded from environment variables / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


class ConfigError(RuntimeError):
    """Raised when required configuration (e.g. an API key) is missing."""


@dataclass(frozen=True)
class Settings:
    primary_model: str = os.getenv("OSINT_PRIMARY_MODEL", "openai/gpt-oss-120b")
    fallback_model: str = os.getenv("OSINT_FALLBACK_MODEL", "openai/gpt-oss-20b")
    max_pages: int = int(os.getenv("OSINT_MAX_PAGES", "15"))
    request_delay: float = float(os.getenv("OSINT_REQUEST_DELAY", "1.0"))
    request_timeout: float = float(os.getenv("OSINT_REQUEST_TIMEOUT", "30"))
    # Dynamically generated sitemaps (e.g. WordPress/Yoast) can take 40 s+ to start; cached after.
    sitemap_timeout: float = float(os.getenv("OSINT_SITEMAP_TIMEOUT", "120"))
    max_page_chars: int = int(os.getenv("OSINT_MAX_PAGE_CHARS", "6000"))
    max_page_windows: int = int(os.getenv("OSINT_MAX_PAGE_WINDOWS", "4"))  # LLM calls per long people page
    max_profiles: int = int(os.getenv("OSINT_MAX_PROFILES", "40"))
    max_pdf_pages: int = int(os.getenv("OSINT_MAX_PDF_PAGES", "15"))
    embed_model: str = os.getenv("OSINT_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    rag_pdf_pages: int = int(os.getenv("OSINT_RAG_PDF_PAGES", "80"))
    # Delete saved reports/run files/indexes older than this many days at the end of each run (0 = keep).
    retention_days: float = float(os.getenv("OSINT_RETENTION_DAYS", "0"))
    user_agent: str ="CS466-OSINT-Recon/0.1 (student research project; passive, rate-limited)"
    output_dir: Path = PROJECT_ROOT / "output"


SETTINGS = Settings()


def tracing_enabled() -> bool:
    """LangChain/LangGraph send traces to LangSmith automatically when these env vars are set."""
    flag = (os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2") or "").lower() == "true"
    return flag and bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))


def run_config(address: str | None, company: str | None) -> dict:
    """RunnableConfig for graph runs: names/tags/metadata show up in the LangSmith UI."""
    return {
        "run_name": "osint-recon",
        "tags": ["osint", "cs466"],
        "metadata": {"address": address or "", "company": company or ""},
    }


def require_keys(need_llm: bool = True, need_search: bool = True) -> None:
    """Fail fast with a readable message if API keys are missing.

    Each caller asks only for what it uses: the LLM needs the Groq key, web search the Tavily key (so
    no-LLM mode works without a Groq key, and Q&A over a saved index without a Tavily key)."""
    wanted = (("GROQ_API_KEY",) if need_llm else ()) + (("TAVILY_API_KEY",) if need_search else ())
    missing = [k for k in wanted if not os.getenv(k)]
    if missing:
        raise ConfigError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Copy .env.example to .env and add your keys."
        )
