from osint.attack import annotate, coverage, label, map_finding


def test_email_findings_map_to_phishing_and_identity_techniques():
    assert map_finding({"title": "Email spoofability rated HIGH for x.edu", "category": "email security"}) == [
        "T1566", "T1656"]
    fmt = map_finding({"title": "Predictable email address format", "category": "people exposure"})
    assert "T1589.002" in fmt and "T1110.003" in fmt


def test_infrastructure_and_document_findings():
    ct = map_finding({"title": "Sensitive hostnames listed in Certificate Transparency logs",
                      "evidence": "remote access: vpn.x.edu"})
    assert {"T1596.003", "T1133"} <= set(ct)
    assert "T1592.002" in map_finding({"title": "Document metadata reveals internal software versions"})
    assert "T1594" in map_finding({"title": "Sensitive internal document publicly accessible: Handbook"})


def test_whole_words_only_and_fallback():
    assert "T1133" not in map_finding({"title": "Provision of services"})     # 'vpn' not in 'provision'
    assert map_finding({"title": "Something odd", "category": "people exposure"}) == ["T1589"]
    assert map_finding({"title": "Something odd", "category": "other"}) == []


def test_annotate_and_coverage():
    fs = annotate([{"title": "Predictable email address format"}, {"title": "Email spoofability rated HIGH"}])
    assert all("attack" in f for f in fs)
    cov = dict(coverage(fs))
    assert cov[label("T1589.002")] == 1 and label("T1566").startswith("T1566 Phishing")


def test_llm_hyphen_variants():
    assert "T1591.004" in map_finding({"title": "Help‑Desk Password‑Reset Process Exposed"})
