"""Offline tests for SPF/DMARC parsing and spoofability rating."""

from osint.tools.dns_recon import parse_dmarc, parse_spf, rate_spoofability, spf_vendors


def test_strict_domain_is_low():
    spf = parse_spf(["v=spf1 include:_spf.google.com -all"])
    dmarc = parse_dmarc(["v=DMARC1; p=reject; rua=mailto:d@x.com"])
    assert rate_spoofability(spf, dmarc)[0] == "low"


def test_quarantine_is_medium_and_pct_counts():
    spf = parse_spf(["v=spf1 -all"])
    assert rate_spoofability(spf, parse_dmarc(["v=DMARC1; p=quarantine"]))[0] == "medium"
    assert rate_spoofability(spf, parse_dmarc(["v=DMARC1; p=reject; pct=20"]))[0] == "medium"


def test_missing_or_monitor_only_dmarc_is_high():
    spf = parse_spf(["v=spf1 include:x -all"])
    assert rate_spoofability(spf, parse_dmarc([]))[0] == "high"
    assert rate_spoofability(spf, parse_dmarc(["v=DMARC1; p=none"]))[0] == "high"
    assert rate_spoofability(parse_spf(["v=spf1 +all"]), parse_dmarc(["v=DMARC1; p=reject"]))[0] == "high"


def test_spf_parsing_and_vendors():
    spf = parse_spf(["google-site-verification=abc", "v=spf1 include:technolutions.net include:sendgrid.net ~all"])
    assert spf["all"] == "~all" and spf["includes"] == ["technolutions.net", "sendgrid.net"]
    assert spf_vendors(spf["includes"]) == ["Slate CRM (Technolutions) (technolutions.net)", "SendGrid (sendgrid.net)"]
