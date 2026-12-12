"""Offline tests for profile enrichment and the people merge reducer."""

from osint.enrich import extract_profile_contacts, merge_people
from osint.media import associate_media

AMY = ("Psychology Department Bradley Hall 80 (309) 677-2584 lasdean@bradley.edu Amy Bacon Associate Professor "
       "Bradley Hall 73 (309) 677-2587 akbacon@bradley.edu Education B.A.: University of Texas")


def test_profile_contacts_prefers_personal_email_and_nearest_phone():
    email, phone = extract_profile_contacts(AMY, "Amy Bacon", "bradley.edu")
    assert email == "akbacon@bradley.edu"
    assert phone == "(309) 677-2587"


def test_profile_contacts_rejects_unrelated_or_offsite_email():
    assert extract_profile_contacts("Contact lasdean@bradley.edu (309) 677-2584", "Amy Bacon", "bradley.edu") == (None, None)
    assert extract_profile_contacts("amy.bacon@gmail.com", "Amy Bacon", "bradley.edu")[0] is None


def test_merge_people_fills_gaps_without_overwriting():
    base = [{"name": "Amy Bacon", "email": None, "phone": "111", "social_links": ["a"]}]
    merged = merge_people(base, [{"name": "amy bacon", "email": "akbacon@x.edu", "phone": "999", "social_links": ["a", "b"]},
                                 {"name": "Rob Prescott", "email": "p@x.edu"}])
    assert merged[0]["email"] == "akbacon@x.edu" and merged[0]["phone"] == "111"
    assert merged[0]["social_links"] == ["a", "b"]
    assert [p["name"] for p in merged] == ["Amy Bacon", "Rob Prescott"]
    assert base[0]["email"] is None  # reducer must not mutate its inputs


def test_profile_links_found_on_listing_pages():
    html = """<main><div><a href="/faculty-staff/amy-bacon/">Amy Bacon</a><p>Professor</p></div>
              <div><h3>Rob Prescott</h3><a href="https://other.com/rob-prescott">x</a></div></main>"""
    media, _ = associate_media(html, "https://www.x.edu/staff/", ["Amy Bacon", "Rob Prescott"])
    assert media["Amy Bacon"]["profile_url"] == "https://www.x.edu/faculty-staff/amy-bacon/"
    assert media["Rob Prescott"]["profile_url"] is None  # off-site links are never followed


def test_person_key_ignores_titles_initials_suffixes():
    from osint.analysis import person_key

    assert person_key("Dr. Michael R. Lane") == person_key("Michael Lane") == "michael lane"
    assert person_key("Leo Harmon, Jr.") == "leo harmon"
    assert person_key("Hon. Ray LaHood") == "ray lahood"
    assert person_key("Lawrence “Will” Williams") == "lawrence williams"
    assert person_key("Madonna") == "madonna"


def test_merge_people_uses_person_key():
    merged = merge_people([{"name": "Dr. Angie Cooksy", "email": None}], [{"name": "Angie Cooksy", "email": "ac@x.edu"}])
    assert len(merged) == 1 and merged[0]["email"] == "ac@x.edu" and merged[0]["name"] == "Dr. Angie Cooksy"


def test_normalize_phone():
    from osint.analysis import normalize_phone

    assert normalize_phone("1 (309) 677-3096") == "(309) 677-3096"
    assert normalize_phone("309.677.2587") == "(309) 677-2587"
    assert normalize_phone("tel:3096772587") == "(309) 677-2587"
    assert normalize_phone("(309) 677-2000 ext. 45") == "(309) 677-2000 ext. 45"
    assert normalize_phone("(800) 327-7886, (309) 677-3156") == "(800) 327-7886, (309) 677-3156"
    assert normalize_phone("+44 20 7946 0958") == "+44 20 7946 0958"
    assert normalize_phone("  ") is None


def test_infer_missing_emails():
    from osint.analysis import infer_email_format, infer_missing_emails

    known = [("Jane Doe", "jdoe@x.edu"), ("John Smith", "jsmith@x.edu"), ("Ann Lee", "alee@x.edu")]
    fmt = infer_email_format(known)
    people = [{"name": "Dr. Mary-Kate O'Neil"}, {"name": "Bob Ray", "email": "bob@x.edu"},
              {"name": "Trustee Person", "affiliation": "affiliate"}]
    assert infer_missing_emails(people, fmt) == [{"name": "Dr. Mary-Kate O'Neil", "email_inferred": "moneil@x.edu"}]


def test_infer_missing_emails_refuses_weak_patterns():
    from osint.analysis import infer_email_format, infer_missing_emails

    weak = infer_email_format([("Jane Doe", "jdoe@x.edu"), ("John Smith", "john.smith@x.edu")])
    assert infer_missing_emails([{"name": "Amy Bacon"}], weak) == []          # too few samples
    mid = infer_email_format([("Amy Bacon", "akbacon@x.edu")] * 4)
    assert infer_missing_emails([{"name": "Rob Lane"}], mid) == []            # needs a middle initial


def test_baseline_findings_and_ranking():
    from osint.analysis import baseline_findings
    from osint.graph import _rank

    sec = {"domain": "x.edu", "spoofability": "high", "spf": {"record": None}, "dmarc": {"record": None},
           "reasons": ["No DMARC record"], "senders": ["SendGrid (sendgrid.net)"]}
    people = [{"name": f"P{i} Q{i}", "email": f"p{i}@x.edu", "phone": None, "source_url": "u"} for i in range(12)]
    state = {"email_security": sec, "employees": people,
             "email_format": {"pattern": "flast", "confidence": 0.8, "description": "flast", "matches": 8,
                              "tested": 10, "domain": "x.edu"},
             "documents": [{"title": "IT Manual", "sensitivity": "high", "url": "u", "security_relevant_items": []}]}
    f = baseline_findings(state)
    titles = [x["title"] for x in f]
    assert any("spoofability rated HIGH" in t for t in titles)
    assert "Predictable email address format" in titles
    assert any(t.startswith("Sensitive internal document") for t in titles)
    ranked = _rank(f + [{"title": "predictable  EMAIL address format!", "severity": "info"}])
    assert ranked[0]["severity"] == "high" and len(ranked) == len(f)   # duplicate title dropped


def test_rank_drops_paraphrased_duplicates():
    from osint.graph import _rank

    auto = {"title": "Predictable email address format", "severity": "medium", "source": "automated check"}
    para = {"title": "Predictable email format facilitates credential harvesting", "severity": "high",
            "source": "LLM analysis"}
    other = {"title": "Help desk accepts password resets by phone", "severity": "high", "source": "LLM analysis"}
    out = _rank([para, other, auto])
    assert [f["title"] for f in out] == [other["title"], auto["title"]]


def test_profile_priority_puts_high_value_staff_first():
    from osint.graph import _profile_priority

    people = [
        {"name": "Advisor", "affiliation": "affiliate"},
        {"name": "Prof", "title": "Professor of History", "email": None},
        {"name": "IT Admin", "title": "Systems Administrator", "department": "Information Technology",
         "email": "a@x.edu", "phone": "1", "photo_url": None},
        {"name": "Payroll", "title": "Payroll Coordinator", "email": None},
    ]
    assert [p["name"] for p in sorted(people, key=_profile_priority)] == ["Payroll", "IT Admin", "Prof", "Advisor"]


def test_file_links_are_not_profile_pages():
    from osint.media import associate_media

    html = """<main><div><h3>Jane Doe</h3><a href="/wp-content/uploads/jane-doe-cv.pdf">CV</a>
              <a href="/people/jane-doe/">Jane Doe</a></div><div><h3>John Roe</h3>
              <a href="/files/john-roe.pdf">John Roe</a></div></main>"""
    media, _ = associate_media(html, "https://www.x.edu/staff/", ["Jane Doe", "John Roe"])
    assert media["Jane Doe"]["profile_url"] == "https://www.x.edu/people/jane-doe/"
    assert media["John Roe"]["profile_url"] is None


def test_profile_phone_skips_a_fax_next_to_the_email():
    page = "Jane Doe\nProfessor of Biology\nPhone: (309) 677-1111\nFax: (309) 677-2222\nEmail: jdoe@x.edu\nOffice: Olin Hall"
    assert extract_profile_contacts(page, "Jane Doe", "x.edu") == ("jdoe@x.edu", "(309) 677-1111")
    only_fax = "Jane Doe, Professor. Fax: (309) 677-2222. jdoe@x.edu"
    assert extract_profile_contacts(only_fax, "Jane Doe", "x.edu") == ("jdoe@x.edu", None)


def test_profile_phone_is_measured_from_the_name_on_pages_with_dashes_and_quotes():
    page = "Main office (309) 677-9999 " + "—’" * 120 + " Jane Doe, Professor of Biology (309) 677-1234"
    assert extract_profile_contacts(page, "Jane Doe", "x.edu") == (None, "(309) 677-1234")
    accented = "Department (309) 677-9999 " + "—" * 240 + " José Muñoz, Lecturer, (309) 677-4321"
    assert extract_profile_contacts(accented, "José Muñoz", "x.edu") == (None, "(309) 677-4321")
