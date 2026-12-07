import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest


@pytest.fixture(autouse=True)
def _no_dns_in_tests(monkeypatch):
    """Tests use fake hosts (x.edu); the SSRF guard's DNS check is tested explicitly in test_ssrf."""
    from osint.tools import crawler

    monkeypatch.setattr(crawler, "SSRF_GUARD", False)


@pytest.fixture(autouse=True)
def _no_llm_cache(monkeypatch):
    """Keep tests independent: the LLM response cache is exercised explicitly in test_llm_cache."""
    from osint import llm

    monkeypatch.setattr(llm, "CACHE_HOURS", 0)


@pytest.fixture(autouse=True)
def _no_web_archive(monkeypatch):
    """No archive.org calls from tests; tests/test_wayback.py drives the module with fakes."""
    from osint.tools import wayback

    monkeypatch.setattr(wayback, "CHECK_LIMIT", 0)


@pytest.fixture(autouse=True)
def _wayback_cache_in_tmp(monkeypatch, tmp_path):
    """The archive listing cache must not read or write the real output/cache folder."""
    from osint.tools import wayback

    monkeypatch.setattr(wayback, "_cache_path", lambda domain, limit: tmp_path / f"wayback_{domain}_{limit}.json")


@pytest.fixture(autouse=True)
def _no_identity_lookups(monkeypatch):
    """No ORCID/Gravatar calls from tests; tests/test_identities.py drives the module with fakes."""
    from osint.tools import identities

    monkeypatch.setattr(identities, "ORCID_ON", False)
    monkeypatch.setattr(identities, "GRAVATAR_ON", False)


@pytest.fixture(autouse=True)
def _photos_in_tmp(monkeypatch, tmp_path):
    """Photo copies go to a temp folder, never the real output/photos."""
    from osint import photos

    monkeypatch.setattr(photos, "photo_dir", lambda: tmp_path / "photos")
