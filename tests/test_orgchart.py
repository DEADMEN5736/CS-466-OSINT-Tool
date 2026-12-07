from osint.orgchart import direct_reports, infer_org_chart, seniority, to_dot


def test_seniority_levels():
    assert seniority("President") == 1
    assert seniority("Vice President for Advancement") == 2
    assert seniority("Chief Information Security Officer") == 2
    assert seniority("Dean of the College of Business") == 3
    assert seniority("Director of IT") == 4
    assert seniority("Assistant Director of IT") == 5
    assert seniority("Network Engineer") == 6
    assert seniority("Executive Assistant to the President") == 7
    assert seniority("President of the Faculty Senate") != 1


def test_reporting_lines():
    people = [
        {"name": "Pat Prez", "title": "President", "source_url": "https://x.edu/leadership"},
        {"name": "Vic Adv", "title": "Vice President for Advancement", "source_url": "https://x.edu/leadership"},
        {"name": "Ann Lee", "title": "Director of Information Technology", "department": "IT"},
        {"name": "Bo Ng", "title": "Network Engineer", "department": "IT"},
        {"name": "Cy Do", "title": "Director of Advancement Services", "source_url": "https://x.edu/giving/team"},
        {"name": "No Title", "title": None, "source_url": "https://x.edu/giving/team"},
        {"name": "Tia Trustee", "title": "Trustee", "affiliation": "affiliate"},
    ]
    chart = {r["name"]: r for r in infer_org_chart(people)}
    assert "Tia Trustee" not in chart                                      # employees only
    assert chart["Pat Prez"]["manager"] is None
    assert chart["Vic Adv"]["manager"] == "Pat Prez"                        # same page, more senior
    assert chart["Bo Ng"]["manager"] == "Ann Lee"                           # same department
    assert chart["Ann Lee"]["manager"] == "Pat Prez"                        # unit head, assumed top
    assert chart["Cy Do"]["manager"] == "Vic Adv"                           # shares 'advancement' with the VP's title
    assert chart["No Title"]["manager"] is None                             # no guessing without a title
    reports = direct_reports(list(chart.values()))
    assert sorted(reports["Pat Prez"]) == ["Ann Lee", "Vic Adv"]
    dot = to_dot(list(chart.values()))
    assert dot.startswith("digraph") and '"Ann Lee" -> "Bo Ng";' in dot
