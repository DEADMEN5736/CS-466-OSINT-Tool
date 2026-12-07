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
