"""Offline tests for Certificate Transparency subdomain classification."""

import pytest

from osint.tools import subdomains as sd


def test_classify_tags_and_ordering():
    hosts = sd.classify({"vpn.x.edu", "www.x.edu", "dev-portal.x.edu", "x.edu", "news.x.edu"}, "x.edu")
    by_host = {h["host"]: h["tags"] for h in hosts}
    assert by_host["vpn.x.edu"] == ["remote access"]
    assert by_host["dev-portal.x.edu"] == ["non-production", "portal"]
    assert by_host["www.x.edu"] == [] and by_host["x.edu"] == []
    assert [h["host"] for h in hosts][:2] == ["dev-portal.x.edu", "vpn.x.edu"]   # interesting first


def test_fetch_ct_names_filters_and_dedupes(monkeypatch):
    class R:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return [{"name_value": "*.x.edu\nvpn.x.edu"}, {"name_value": "VPN.x.edu"},
                    {"name_value": "evil-x.edu"}, {"name_value": "mail.x.edu.attacker.com"}]

    monkeypatch.setattr(sd.requests, "get", lambda *a, **k: R())
    assert sd.fetch_ct_names("x.edu") == {"x.edu", "vpn.x.edu"}


def test_fetch_ct_names_error(monkeypatch):
    def boom(*a, **k):
        raise sd.requests.Timeout("slow")

    monkeypatch.setattr(sd.requests, "get", boom)
    with pytest.raises(sd.SubdomainError):
        sd.fetch_ct_names("x.edu")


def test_subdomain_finding():
    from osint.analysis import baseline_findings

    subs = {"interesting": [{"host": "vpn.x.edu", "tags": ["remote access"]},
                            {"host": "mail.x.edu", "tags": ["mail"]}]}
    f = [x for x in baseline_findings({"subdomains": subs}) if x["category"] == "infrastructure"]
    assert len(f) == 1 and f[0]["severity"] == "medium" and "vpn.x.edu" in f[0]["evidence"]


def test_enumerate_marks_live_stale_and_private(monkeypatch):
    monkeypatch.setattr(sd, "fetch_ct_names", lambda d: {"vpn.x.edu", "dev.x.edu", "sso.x.edu", "www.x.edu"})
    monkeypatch.setattr(sd, "resolve_public", lambda hosts, workers=8: {
        "vpn.x.edu": ["136.176.0.10"], "dev.x.edu": [], "sso.x.edu": ["10.1.2.3"]})
    r = sd.enumerate_subdomains("x.edu")
    by = {h["host"]: h for h in r["interesting"]}
    assert by["vpn.x.edu"]["live"] is True and by["dev.x.edu"]["live"] is False
    assert by["sso.x.edu"]["private_ips"] == ["10.1.2.3"] and r["live"] == 2 and r["stale"] == 1

    from osint.analysis import baseline_findings

    titles = {f["title"]: f for f in baseline_findings({"subdomains": r})}
    assert "dev.x.edu" not in titles["Sensitive hostnames listed in Certificate Transparency logs"]["evidence"]
    assert "sso.x.edu -> 10.1.2.3" in titles["Public DNS reveals internal IP addresses"]["evidence"]


def test_audit_log_records_requests_and_blocks(monkeypatch):
    from osint.audit import AUDIT, describe
    from osint.tools import crawler

    AUDIT.reset()
    f = crawler.ScopedFetcher("x.edu")
    try:
        f.get("https://evil.com/")
    except crawler.OutOfScopeError:
        pass
    AUDIT.record("target", "https://www.x.edu/a", "HTTP 200")
    AUDIT.record("target", "https://www.x.edu/b", "cache")
    AUDIT.record("third-party", "x.edu MX", "HTTP 200", service="DNS")
    s = AUDIT.summary("x.edu")
    assert s == {"target_requests": 1, "from_cache": 1, "blocked": 1, "third_party": 1, "out_of_scope_sent": 0}
    assert AUDIT.entries()[0]["outcome"] == "out of scope"
    assert "0 out-of-scope requests sent" in describe(s)


class _Resp:
    def __init__(self, status, data=None):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise sd.requests.HTTPError(f"{self.status_code} error")


def test_certspotter_fallback_when_crtsh_is_down(monkeypatch):
    calls = []
    page1 = [{"id": str(i), "dns_names": [f"h{i}.x.edu", "*.x.edu", "other.com"]} for i in range(100)]
    page2 = [{"id": "200", "dns_names": ["vpn.x.edu"]}]

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append((url, dict(params or {})))
        if "crt.sh" in url:
            return _Resp(502)
        return _Resp(200, page2 if params.get("after") else page1)

    monkeypatch.setattr(sd.requests, "get", fake_get)
    names = sd.fetch_ct_names("x.edu")
    assert "vpn.x.edu" in names and "h99.x.edu" in names and "x.edu" in names and "other.com" not in names
    assert calls[2][1]["after"] == "99"                       # paged with the last id
    assert len(calls) == 3


def test_certspotter_keeps_partial_results_and_both_down_raises(monkeypatch):
    full = [{"id": str(i), "dns_names": [f"h{i}.x.edu"]} for i in range(100)]
    monkeypatch.setattr(sd.requests, "get", lambda url, params=None, **k:
                        _Resp(502) if "crt.sh" in url else (_Resp(429) if params.get("after") else _Resp(200, full)))
    assert len(sd.fetch_ct_names("x.edu")) == 100            # a 429 on page 2 keeps page 1
    monkeypatch.setattr(sd.requests, "get", lambda *a, **k: _Resp(503))
    try:
        sd.fetch_ct_names("x.edu")
    except sd.SubdomainError as e:
        assert "crt.sh" in str(e) and "Cert Spotter" in str(e)
    else:
        raise AssertionError("expected SubdomainError")
