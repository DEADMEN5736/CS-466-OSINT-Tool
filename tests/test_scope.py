"""Multi-domain scope: parsing operator-listed domains and enforcing them in the crawler and audit."""

from osint import graph
from osint.audit import AuditLog
from osint.tools import crawler
from osint.tools.crawler import in_scope, scope_domains, scope_label


def test_in_scope_accepts_any_listed_domain():
    scope = "bradley.edu,bradleybraves.com"
    assert in_scope("https://www.bradley.edu/x", scope)
    assert in_scope("https://bradleybraves.com/staff", scope)
    assert in_scope("https://shop.bradleybraves.com/", scope)
    assert not in_scope("https://evilbradleybraves.com/", scope)
    assert not in_scope("https://bradleybraves.com.evil.net/", scope)
    assert not in_scope("https://example.com/", scope)
    assert in_scope("https://www.bradley.edu/", "bradley.edu")  # single domain unchanged


def test_scope_helpers():
    assert scope_domains(" Bradley.edu , bradleybraves.com,") == ["bradley.edu", "bradleybraves.com"]
    assert scope_label("bradley.edu,bradleybraves.com") == "*.bradley.edu, *.bradleybraves.com"


def test_parse_extra_domains_normalizes_and_rejects():
    ok, problems = graph.parse_extra_domains("https://www.BradleyBraves.com/staff, bradleybraves.com  example.org")
    assert ok == ["bradleybraves.com", "example.org"] and problems == []
    ok, problems = graph.parse_extra_domains(["10.0.0.1", "intranet.corp", "not a domain", "team.github.io"])
    assert ok == [] and len(problems) == 4
    assert any("shared platform" in p for p in problems)
    ok, problems = graph.parse_extra_domains([f"d{i}.com" for i in range(7)])
    assert problems and "At most" in problems[0]
    assert graph.parse_extra_domains(None) == ([], [])


def test_validate_input_carries_extra_domains(monkeypatch):
    monkeypatch.setattr(graph, "require_keys", lambda **k: None)
    out = graph.validate_input({"website": "https://www.bradley.edu", "authorized": True,
                                "extra_domains": "bradleybraves.com"})
    assert out["status"] == "ok" and out["extra_domains"] == ["bradleybraves.com"]
    bad = graph.validate_input({"website": "https://www.bradley.edu", "authorized": True,
                                "extra_domains": "localhost"})
    assert bad["status"] == "failed"


def test_initial_state_and_audit_with_several_domains():
    st = graph.initial_state(website="https://www.bradley.edu", authorized=True, extra_domains=["bradleybraves.com"])
    assert st["extra_domains"] == ["bradleybraves.com"]
    log = AuditLog()
    log.record("target", "https://bradleybraves.com/", "HTTP 200")
    log.record("target", "https://other.com/", "HTTP 200")
    assert log.summary("bradley.edu,bradleybraves.com")["out_of_scope_sent"] == 1


def test_fetcher_blocks_outside_combined_scope():
    f = crawler.ScopedFetcher("bradley.edu,bradleybraves.com")
    try:
        f.get("https://example.com/")
    except crawler.OutOfScopeError as e:
        assert "*.bradley.edu, *.bradleybraves.com" in str(e)
    else:
        raise AssertionError("expected OutOfScopeError")


def test_discover_crawls_extra_domains_and_searches_them(monkeypatch):
    from osint.tools.crawler import FetchedPage

    fetched, searched = [], []

    class FakeFetcher:
        def fetch_page(self, url):
            fetched.append(url)
            if url.startswith("https://www.bradleybraves.com"):
                raise crawler.FetchError("no www")
            links = {"https://www.bradley.edu/": ["https://www.bradley.edu/about/staff/"],
                     "https://bradleybraves.com/": ["https://bradleybraves.com/staff-directory",
                                                    "https://evil.com/staff"]}[url]
            return FetchedPage(url=url, content_type="html", text="x", links=links)

        def sitemaps_from_robots(self, root):
            return []

        def get(self, url, timeout=None):
            raise crawler.FetchError("no sitemap")

    def fake_search(q, max_results=5, include_domains=None):
        searched.append(tuple(include_domains))
        return [{"url": "https://bradleybraves.com/coaches/"}] if "staff directory" in q else []

    monkeypatch.setattr(graph, "_fetcher", lambda scope: FakeFetcher())
    monkeypatch.setattr(graph, "web_search", fake_search)
    out = graph.discover({"target": {"name": "Bradley University", "website": "https://www.bradley.edu"},
                          "extra_domains": ["bradleybraves.com"], "max_pages": 10})
    assert out["scope_domain"] == "bradley.edu"
    assert out["crawl_scope"] == "bradley.edu,bradleybraves.com"
    assert fetched == ["https://www.bradley.edu/", "https://www.bradleybraves.com/", "https://bradleybraves.com/"]
    assert set(searched) == {("bradley.edu", "bradleybraves.com")}
    picked = out["people_urls"] + out["people_backup"]
    assert "https://bradleybraves.com/staff-directory" in picked
    assert "https://bradleybraves.com/coaches/" in picked
    assert not any("evil.com" in u for u in picked + out["doc_urls"])
