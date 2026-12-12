import pytest

from osint import graph
from osint.tools import wayback
from osint.tools.crawler import FetchError


class FakeResp:
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return [["original", "timestamp", "mimetype"],
                ["http://www.x.edu/about/staff/?sort=a", "20190101000000", "text/html"],
                ["https://www.x.edu/about/staff", "20200101000000", "text/html"],          # duplicate
                ["https://www.x.edu/hr/Employee_Handbook_2018.pdf", "20180505000000", "application/pdf"],
                ["https://www.x.edu/news/2019/game-recap", "20190202000000", "text/html"],   # not interesting
                ["https://evil-x.edu/staff", "20190202000000", "text/html"]]                # other domain


def test_archived_urls_filters_and_dedupes(monkeypatch):
    monkeypatch.setattr(wayback.requests, "get", lambda *a, **k: FakeResp())
    got = wayback.archived_urls("x.edu")
    assert [(a["url"], a["kind"]) for a in got] == [("https://www.x.edu/about/staff", "people"),
                                                    ("https://www.x.edu/hr/Employee_Handbook_2018.pdf", "document")]
    assert got[1]["archive_url"].startswith("https://web.archive.org/web/20180505000000/")
    assert [a["kind"] for a in wayback.pick_for_check(got, 5)] == ["document", "people"]


def test_check_removed_and_finding(monkeypatch):
    class Fetcher:
        def get(self, url):
            if url.endswith(".pdf"):
                raise FetchError(f"Failed to fetch {url}: 404 Client Error: Not Found")
            return object()

    cands = [{"url": "https://www.x.edu/hr/h.pdf", "timestamp": "20180505000000", "kind": "document",
              "archive_url": "https://web.archive.org/web/20180505000000/https://www.x.edu/hr/h.pdf"},
             {"url": "https://www.x.edu/about/staff", "timestamp": "20200101000000", "kind": "people",
              "archive_url": "a"}]
    checked = wayback.check_removed(Fetcher(), cands)
    assert [c["status"] for c in checked] == ["removed", "live"]

    from osint.analysis import baseline_findings
    f = [f for f in baseline_findings({"wayback": {"checked": checked}}) if "web archives" in f["title"]]
    assert f and f[0]["severity"] == "medium" and "h.pdf" in f[0]["evidence"]


def test_archive_node(monkeypatch):
    monkeypatch.setattr(wayback, "CHECK_LIMIT", 3)
    monkeypatch.setattr(wayback, "archived_urls", lambda d: [
        {"url": "https://www.x.edu/old.pdf", "timestamp": "2018", "kind": "document", "archive_url": "a"}])
    monkeypatch.setattr(graph, "_fetcher", lambda scope: type("F", (), {
        "get": lambda self, u: (_ for _ in ()).throw(FetchError("410 Gone"))})())
    out = graph.archive_recon({"target": {"website": "https://www.x.edu/"}})
    assert out["wayback"]["checked"][0]["status"] == "removed"
    assert "1 removed" in out["log"][0]


class Resp503:
    status_code = 503

    def raise_for_status(self):
        import requests

        e = requests.HTTPError("503 Server Error")
        e.response = self
        raise e


def test_archive_503_is_retried_then_cached(monkeypatch):
    monkeypatch.setattr(wayback.cancel, "sleep", lambda s: None)
    calls = []

    def get(*a, **k):
        calls.append(1)
        return Resp503() if len(calls) == 1 else FakeResp()

    monkeypatch.setattr(wayback.requests, "get", get)
    assert len(wayback.archived_urls("x.edu")) == 2 and len(calls) == 2
    # a second run within a day reuses the listing: no request at all
    monkeypatch.setattr(wayback.requests, "get", lambda *a, **k: pytest.fail("should use the cache"))
    assert len(wayback.archived_urls("x.edu")) == 2


def test_archive_outage_falls_back_to_stale_listing(monkeypatch):
    monkeypatch.setattr(wayback.cancel, "sleep", lambda s: None)
    monkeypatch.setattr(wayback.requests, "get", lambda *a, **k: FakeResp())
    wayback.archived_urls("x.edu")
    monkeypatch.setattr(wayback, "FRESH_HOURS", 0)  # too old to reuse, young enough to fall back on
    monkeypatch.setattr(wayback.requests, "get", lambda *a, **k: Resp503())
    assert len(wayback.archived_urls("x.edu")) == 2
    monkeypatch.setattr(wayback, "STALE_DAYS", 0)
    with pytest.raises(wayback.WaybackError):
        wayback.archived_urls("x.edu")
