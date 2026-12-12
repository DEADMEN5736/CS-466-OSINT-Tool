"""Redirects are followed one hop at a time, and every hop is checked before it is requested."""

import io
import socket

import pytest
import requests

from osint.audit import AUDIT
from osint.tools import crawler


def _response(url, status=200, location=None, body=b"<html><main>Jane Doe, Registrar</main></html>",
              ctype="text/html; charset=utf-8"):
    r = requests.Response()
    r.status_code, r.url = status, url
    r.headers["Content-Type"] = ctype
    if location:
        r.headers["Location"] = location
    data = io.BytesIO(body)

    class Raw:  # urllib3's read(amt, decode_content=...)
        def read(self, n, decode_content=True):
            return data.read(n)

        def close(self):
            pass
    r.raw = Raw()
    r._content = body if status == 200 and not location else b""
    return r


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A fetcher whose session answers from `routes` (url -> (status, location)) and logs every request."""
    monkeypatch.setattr(crawler.SETTINGS.__class__, "request_delay", 0.0, raising=False)
    monkeypatch.setattr(crawler.cancel, "sleep", lambda s: None)
    AUDIT.reset()
    f = crawler.ScopedFetcher("x.edu")
    f.cache = crawler.ResponseCache(tmp_path, 24)
    routes: dict[str, tuple[int, str | None]] = {}
    calls: list[tuple[str, dict]] = []

    def get(url, **kw):
        calls.append((url, kw))
        if url.endswith("/robots.txt"):
            status, loc = routes.get(url, (200, None))
            r = _response(url, status, loc, body=b"User-agent: *\nDisallow: /private\n", ctype="text/plain")
            r._content = b"User-agent: *\nDisallow: /private\n" if status == 200 else b""
            return r
        status, loc = routes.get(url, (200, None))
        return _response(url, status, loc)

    monkeypatch.setattr(f.session, "get", get)
    return f, routes, calls


def _requested(calls):
    return [u for u, _ in calls]


def test_in_scope_redirect_is_followed_and_each_hop_is_logged(site):
    f, routes, calls = site
    routes["https://www.x.edu/old-staff"] = (301, "/staff")
    page = f.fetch_page("https://www.x.edu/old-staff")
    assert page.url == "https://www.x.edu/staff" and "Jane Doe" in page.text
    assert all(kw.get("allow_redirects") is False for u, kw in calls)   # requests never follows on its own
    hops = [(e["url"], e["outcome"]) for e in AUDIT.entries() if e["kind"] == "target" and "robots" not in e["url"]]
    assert hops == [("https://www.x.edu/old-staff", "HTTP 301"), ("https://www.x.edu/staff", "HTTP 200")]


def test_redirect_out_of_scope_is_blocked_before_it_is_sent(site):
    f, routes, calls = site
    routes["https://www.x.edu/people"] = (302, "https://www.other-company.com/people")
    with pytest.raises(crawler.OutOfScopeError, match="other-company.com"):
        f.get("https://www.x.edu/people")
    assert not any("other-company" in u for u in _requested(calls))
    blocked = [e for e in AUDIT.entries() if e["kind"] == "blocked"]
    assert blocked and "other-company.com" in blocked[0]["url"] and "out of scope" in blocked[0]["outcome"]
    assert AUDIT.summary("x.edu")["out_of_scope_sent"] == 0


def test_redirect_to_internal_address_is_blocked(site, monkeypatch):
    f, routes, calls = site
    monkeypatch.setattr(crawler, "SSRF_GUARD", True)
    table = {"www.x.edu": "93.184.216.34", "intranet.x.edu": "10.0.0.7"}

    def fake_dns(host, *a, **k):
        if host not in table:
            raise socket.gaierror("not found")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (table[host], 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_dns)
    crawler.host_is_public.cache_clear()
    routes["https://www.x.edu/login"] = (302, "http://intranet.x.edu/admin")   # in scope by name only
    try:
        with pytest.raises(crawler.OutOfScopeError, match="10.0.0.7"):
            f.get("https://www.x.edu/login")
    finally:
        crawler.host_is_public.cache_clear()
    assert not any("intranet" in u for u in _requested(calls))


def test_redirect_into_a_robots_disallowed_path_is_not_followed(site):
    f, routes, calls = site
    routes["https://www.x.edu/team"] = (302, "/private/team")
    with pytest.raises(crawler.FetchError, match="robots.txt"):
        f.get("https://www.x.edu/team")
    assert "https://www.x.edu/private/team" not in _requested(calls)


def test_redirect_loops_stop(site):
    f, routes, _ = site
    routes["https://www.x.edu/a"] = (302, "/b")
    routes["https://www.x.edu/b"] = (302, "/a")
    with pytest.raises(crawler.FetchError, match="Too many redirects"):
        f.get("https://www.x.edu/a")


def test_robots_txt_redirecting_out_of_scope_keeps_the_crawler_out(site):
    f, routes, calls = site
    routes["https://www.x.edu/robots.txt"] = (301, "https://cdn.elsewhere.net/robots.txt")
    assert not f.robots_allows("https://www.x.edu/staff")
    assert "within scope" in f.robots_notes["https://www.x.edu"]
    assert not any("elsewhere" in u for u in _requested(calls))


def test_robots_txt_redirect_within_scope_is_read(site):
    f, routes, _ = site
    routes["https://www.x.edu/robots.txt"] = (301, "https://x.edu/robots.txt")
    assert f.robots_allows("https://www.x.edu/staff")
    assert not f.robots_allows("https://www.x.edu/private/x")


def test_gravatar_photo_copies_do_not_follow_redirects(monkeypatch):
    from osint import photos

    seen = {}

    class Resp:
        status_code, headers, content = 302, {"Location": "http://169.254.169.254/"}, b""

        def raise_for_status(self):
            pass

    def fake_get(url, **kw):
        seen.update(kw)
        return Resp()

    monkeypatch.setattr(photos.requests, "get", fake_get)
    ctype, body = photos._download_gravatar("https://www.gravatar.com/avatar/abc?d=http://169.254.169.254/")
    assert seen.get("allow_redirects") is False and not body
