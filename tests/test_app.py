"""Streamlit UI smoke tests (headless, via streamlit.testing.AppTest; no network or API calls)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "src" / "app.py")


def test_uncertain_target_offers_sites_to_confirm():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["result"] = {
        "status": "failed", "errors": ["Target uncertain: best guess is Some LLC"],
        "target": {"name": "Some LLC", "website": None, "guess": "https://some.example"},
        "candidates": [{"name": "Cafe", "category": "amenity", "distance_m": 40, "website": "https://cafe.example"},
                       {"name": "No Site", "category": "office", "distance_m": 5, "website": None}]}
    at.run()
    assert not at.exception
    picks = [b for b in at.button if b.label.startswith("Use ")]
    assert [b.label.split()[1] for b in picks] == ["https://some.example", "https://cafe.example"]
    picks[1].click()
    at.run()
    assert at.text_input(key="website_input").value == "https://cafe.example"


def test_empty_app_renders():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert any(b.label == "Run reconnaissance" for b in at.button)
