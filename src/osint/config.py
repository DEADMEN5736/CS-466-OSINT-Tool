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
    max_page_chars: int = int(os.getenv("OSINT_MAX_PAGE_CHARS", "6000"))
    max_pdf_pages: int = int(os.getenv("OSINT_MAX_PDF_PAGES", "15"))
    user_agent: str = "CS466-OSINT-Recon/0.1 (student research project; passive, rate-limited)"
    output_dir: Path = PROJECT_ROOT / "output"


SETTINGS = Settings()


def require_keys() -> None:
    """Fail fast with a readable message if API keys are missing."""
    missing = [k for k in ("GROQ_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
    if missing:
        raise ConfigError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Copy .env.example to .env and add your keys."
        )
