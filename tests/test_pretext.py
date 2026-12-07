from osint.pretext import pretext_risks

IT = {"name": "Ann Lee", "title": "Help Desk Manager", "email": "alee@x.edu"}
FIN = {"name": "Sam Ortiz", "title": "Payroll Specialist"}                      # not reachable


def test_pretext_risks_use_run_evidence():
    state = {"employees": [IT, FIN], "email_security": {"spoofability": "high", "dmarc": {"policy": "none"}},
             "email_format": {"pattern": "flast", "confidence": 0.9, "description": "first initial + last name"},
             "documents": [{"title": "IT Handbook", "summary": "Password reset via the help desk",
                            "security_relevant_items": []}]}
    risks = pretext_risks(state)
    assert [r["group"] for r in risks] == ["IT / privileged access"]          # finance has nobody reachable
    r = risks[0]
    assert r["likelihood"] == "high" and r["reachable"] == 1
    assert any("password reset" in e and "IT Handbook" in e for e in r["evidence"])
    assert any("spoofability is high" in e for e in r["evidence"])
    assert r["defenses"] and "T1566.004" in r["attack"]


def test_no_people_no_pretexts():
    assert pretext_risks({"employees": []}) == []


def test_likelihood_differs_by_group_not_just_org_wide_facts():
    from osint.pretext import likelihood

    # org-wide weaknesses alone (spoofable mail, guessable format) can't make a group high
    assert likelihood(0, 0, "high", True, 0)[0] == "medium"
    assert likelihood(1, 10, "medium", True, 0)[0] == "low"
    assert likelihood(5, 13, "medium", True, 0)[0] == "medium"     # several reachable executives
    assert likelihood(34, 34, "medium", True, 1)[0] == "high"      # everyone reachable + a scripted procedure
    assert likelihood(2, 2, "low", False, 0)[0] == "low"
