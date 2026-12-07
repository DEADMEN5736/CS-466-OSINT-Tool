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
