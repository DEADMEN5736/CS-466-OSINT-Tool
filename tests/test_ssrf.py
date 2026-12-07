"""SSRF guard: never crawl hosts that are not public internet hosts."""

import socket

import pytest

from osint.tools import crawler


@pytest.fixture
def dns(monkeypatch):
    table = {"www.x.edu": "93.184.216.34", "intranet.x.edu": "10.1.2.3", "meta.x.edu": "169.254.169.254"}

    def fake_getaddrinfo(host, *a, **k):
        if host not in table:
            raise socket.gaierror("not found")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (table[host], 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    crawler.host_is_public.cache_clear()
    yield
    crawler.host_is_public.cache_clear()


def test_host_is_public(dns):
    assert crawler.host_is_public("www.x.edu") == (True, "")
    for host in ["127.0.0.1", "localhost", "intranet", "printer.local", "[::1]", "169.254.169.254"]:
        assert not crawler.host_is_public(host)[0], host
    ok, why = crawler.host_is_public("intranet.x.edu")
    assert not ok and "10.1.2.3" in why                      # in scope by name, private by address
    assert not crawler.host_is_public("meta.x.edu")[0]
    assert not crawler.host_is_public("gone.x.edu")[0]


def test_fetcher_refuses_private_subdomain(dns, monkeypatch):
    monkeypatch.setattr(crawler, "SSRF_GUARD", True)
    f = crawler.ScopedFetcher("x.edu")
    monkeypatch.setattr(f.session, "get", lambda *a, **k: pytest.fail("network must not be touched"))
    with pytest.raises(crawler.OutOfScopeError, match="non-public"):
        f.get("https://intranet.x.edu/admin")


def test_graph_rejects_internal_target(dns, monkeypatch):
    from osint import graph

    monkeypatch.setattr(crawler, "SSRF_GUARD", True)
    assert graph._unsafe_target("http://127.0.0.1:8501/")
    assert graph._unsafe_target("http://intranet.x.edu/")
    assert graph._unsafe_target("https://www.x.edu/") is None
