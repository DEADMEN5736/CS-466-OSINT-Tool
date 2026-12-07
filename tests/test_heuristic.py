"""No-LLM fallback extraction from a page's name cards."""

from osint import heuristic

PAGE = """<html><body><nav><b>Jane Navlink</b></nav><main>
<h2>Information Technology Staff</h2>
<div class="card"><h3>Ann Lee</h3><p>Director of IT</p><p>Morgan Hall 400</p>
  <a href="mailto:alee@x.edu">alee@x.edu</a><p>(309) 555-1000</p></div>
<div class="card"><h3>Bo Diaz</h3><p>Help Desk Lead</p><a href="mailto:helpme@x.edu">helpme@x.edu</a></div>
<div class="card"><h3>Cy Park</h3><p>Systems Administrator</p></div>
<h2>Council of Advisors</h2>
<div><strong>Di Wong</strong><p>Peoria, IL</p><p>CISO, Example Corp</p></div>
<h2>Contact us</h2><p>Questions? itdesk@x.edu</p>
</main><footer><b>Ed Footer</b> footer@x.edu</footer></body></html>"""


def test_people_from_cards_reads_each_card():
    people = {p["name"]: p for p in heuristic.people_from_cards(PAGE)}
    assert set(people) == {"Ann Lee", "Bo Diaz", "Cy Park", "Di Wong"}         # nav/footer ignored
    ann = people["Ann Lee"]
    assert (ann["title"], ann["email"], ann["phone"], ann["location"]) == (
        "Director of IT", "alee@x.edu", "(309) 555-1000", "Morgan Hall 400")
    assert ann["department"] == "Information Technology Staff" and ann["affiliation"] == "employee"
    assert people["Bo Diaz"]["email"] == "helpme@x.edu"       # the card's only address, card bounded by Cy Park
    assert people["Cy Park"]["email"] is None                 # no address in the card
    di = people["Di Wong"]
    assert di["affiliation"] == "affiliate" and di["title"] == "CISO, Example Corp" and di["email"] is None
    # the shared 'Contact us' address after the last card is never attached to the last person


def test_page_extraction_shape_and_empty_pages():
    out = heuristic.page_extraction(PAGE)
    assert [e.name for e in out.employees][:2] == ["Ann Lee", "Bo Diaz"]
    assert heuristic.page_extraction("<p>No people here.</p>") is None
    assert heuristic.page_extraction("") is None


def test_extract_page_falls_back_when_every_model_fails(monkeypatch):
    from osint import graph
    from osint.tools.crawler import FetchedPage

    def down(schema, prompt):
        raise RuntimeError("All models failed: quota")

    monkeypatch.setattr(graph, "invoke_structured", down)
    page = FetchedPage(url="https://x.edu/it", content_type="html", text="", links=[], html=PAGE)
    result, note, errors = graph._extract_page("X", page, ["text"])
    assert [e.name for e in result.employees] == ["Ann Lee", "Bo Diaz", "Cy Park", "Di Wong"]
    assert note.endswith("(no LLM)") and errors


DOC = ("Acceptable Use of Computing Resources\n"
       "Table of contents ........................................ 3\n"
       "This policy applies to all faculty and staff of the university. "
       "Passwords must be reset every 90 days through the help desk self-service portal. "
       "Remote access to the network requires VPN and Duo multi-factor authentication. "
       "Lost badges and access cards must be reported to University Police immediately. "
       "Purchases over $5,000 require approval from the department chair and the controller. "
       "The library is open late during finals week for everyone.")


def test_document_analysis_without_llm():
    d = heuristic.document_analysis(DOC, "https://x.edu/policies/aup.pdf", {"title": ""})
    assert d.title == "Acceptable Use of Computing Resources" and d.doc_type == "IT/security policy"
    assert d.sensitivity == "high" and "no LLM" in d.summary
    assert any("VPN" in item for item in d.security_relevant_items)
    assert all("library" not in item for item in d.security_relevant_items)
    assert d.security_relevant_items[0].startswith("Passwords")            # kept in document order
    plain = heuristic.document_analysis("Welcome to the Spring concert series. Tickets are free for all.", "u", {})
    assert plain.sensitivity == "low" and plain.security_relevant_items == [] and plain.doc_type == "other"
    assert heuristic.document_analysis("", "https://x.edu/a/handbook.pdf", {"title": "Staff Handbook"}).doc_type \
        == "employee handbook"


def test_analyze_documents_keeps_documents_when_llm_fails(monkeypatch):
    from osint import graph
    from osint.tools.crawler import FetchedPage

    class FakeFetcher:
        def fetch_page(self, url):
            return FetchedPage(url=url, content_type="html", text=DOC * 3, links=[])

    def down(schema, prompt):
        raise RuntimeError("All models failed: quota")

    monkeypatch.setattr(graph, "_fetcher", lambda scope: FakeFetcher())
    monkeypatch.setattr(graph, "invoke_structured", down)
    out = graph.analyze_documents({"target": {"name": "X"}, "scope_domain": "x.edu",
                                   "doc_urls": ["https://x.edu/aup"]})
    assert len(out["documents"]) == 1 and out["documents"][0]["doc_type"] == "IT/security policy"
    assert out["pages_visited"][0]["status"].startswith("ok (keyword fallback")
    assert "read by keywords" in out["log"][0] and out["errors"]


def test_role_mailboxes_are_kept_and_people_are_not():
    html = """<main><h2>IT Services</h2>
      <div><h3>Ann Lee</h3><p>Director</p><a href="mailto:alee@x.edu">alee@x.edu</a></div>
      <div><h3>Bo Diaz</h3><p>Analyst</p></div>
      <h2>Get help</h2><p>Email <a href="mailto:helpdesk@x.edu">the Help Desk</a> or servicedesk@x.edu.</p>
      <p><a href="mailto:bdiaz@x.edu">Bo's address</a></p>
      <h3>Juan Ríos Vega</h3><p>jriosvega@x.edu</p>
      <p>jq7@x.edu</p></main>"""
    out = heuristic.page_extraction(html)
    roles = {r.email: r.label for r in out.role_contacts}
    assert roles == {"helpdesk@x.edu": "the Help Desk", "servicedesk@x.edu": "Get help"}
    # Ann's own address stays on Ann; Bo's and Juan's addresses are people's, jq7@ a personal handle


def test_cards_with_their_own_header_are_read():
    html = """<header class="site"><h2>Bradley Menu</h2><b>Site Admin</b></header><main>
      <article class="post"><header><h2 class="entry-title"><a href="/p/jane-walsh/">Jane Walsh</a></h2></header>
        <div class="entry-content">Vice President for Advancement</div><footer></footer></article>
      <article class="post"><header><h2><a href="/p/tom-ng/">Tom Ng</a></h2></header>
        <div class="entry-content">Director of Alumni Engagement</div></article></main>
      <footer><b>Footer Person</b></footer>"""
    people = {p["name"]: p["title"] for p in heuristic.people_from_cards(html)}
    assert people == {"Jane Walsh": "Vice President for Advancement", "Tom Ng": "Director of Alumni Engagement"}


PROFILE = """<html><body><header><b>Site Menu</b></header><main>
<p>Home / IT / Staff / Austin Bennett</p>
<h1>Austin Bennett</h1><figure><img src="/a.jpg"></figure>
<p>Java Developer</p><p>Morgan Hall 400</p><p>(309) 677-3560</p><a href="/apply">Apply</a>
</main></body></html>"""


def test_job_titles_are_not_names():
    assert heuristic.is_name("Ann Lee") and heuristic.is_name("Mary Head")
    for t in ["Java Developer", "Network Engineer II", "Programmer/Analyst", "Database Administrator"]:
        assert not heuristic.is_name(t), t


def test_profile_title_reads_the_role_line_after_the_name():
    assert heuristic.profile_title(PROFILE, "Austin Bennett") == "Java Developer"
    assert heuristic.profile_title(PROFILE, "Someone Else") is None
    no_role = PROFILE.replace("Java Developer", "Morgan Hall")
    assert heuristic.profile_title(no_role, "Austin Bennett") is None


def test_profile_page_cards_do_not_invent_people():
    people = heuristic.people_from_cards(PROFILE)
    assert "Java Developer" not in {p["name"] for p in people}
    assert all(p["title"] != "Apply" for p in people)


def test_enrich_profiles_fills_missing_title(monkeypatch):
    from osint import graph
    from osint.tools.crawler import FetchedPage

    class Fetcher:
        def fetch_page(self, url):
            return FetchedPage(url=url, content_type="html", text="Austin Bennett Java Developer",
                               links=[], html=PROFILE)

    monkeypatch.setattr(graph, "_fetcher", lambda scope: Fetcher())
    state = {"scope_domain": "x.edu", "pages_visited": [],
             "employees": [{"name": "Austin Bennett", "email": "ab@x.edu", "phone": "309-677-3560",
                            "photo_url": "https://www.x.edu/a.jpg", "profile_url": "https://www.x.edu/p/ab"}]}
    out = graph.enrich_profiles(state)
    assert out["employees"][0]["title"] == "Java Developer"
    assert "1 job titles" in out["log"][0]


TEAM = """<html><body><main><h2>Our Team</h2>
<h4><strong><a href="/p/sw">Scott Williams</a></strong></h4><p>Associate Chair and Lecturer</p>
<h4><strong><a href="/p/dc">Dana Cho</a></strong></h4><p>Chief Information Security Officer</p>
<h2>Council of Advisors</h2>
<p><strong>Kenneth Adams</strong>, Chief Strategy Officer, Foxhole Technology</p>
<p><strong>Grant Yost</strong>, Chief Information Security Officer, Blue Health</p>
<p><a href="/visit">Visit/TOUR</a></p>
</main></body></html>"""


def test_titles_from_nested_name_tags_and_comma_lists():
    got = {p["name"]: p for p in heuristic.people_from_cards(TEAM)}
    assert got["Scott Williams"]["title"] == "Associate Chair and Lecturer"
    assert got["Dana Cho"]["title"] == "Chief Information Security Officer"
    assert got["Kenneth Adams"]["title"] == "Chief Strategy Officer, Foxhole Technology"
    assert got["Kenneth Adams"]["affiliation"] == "affiliate"
    assert got["Grant Yost"]["title"].startswith("Chief Information Security Officer")


def test_center_room_numbers_are_locations_not_titles():
    html = """<main><h2>IT Staff</h2><div><h3>Harmon Channels</h3>
    <p>Business and Engineering Convergence Center 4278</p><p>Audio Visual Technician</p></div></main>"""
    p = heuristic.people_from_cards(html)[0]
    assert p["title"] == "Audio Visual Technician"
    assert p["location"] == "Business and Engineering Convergence Center 4278"
    assert not heuristic.LOCATION.search("Director, Center for Cybersecurity")


def test_accented_names_are_names():
    assert heuristic.is_name("Juan Ríos Vega") and heuristic.is_name("Renée Öztürk")


def test_role_mailbox_labels_are_short_names_not_sentences():
    html = """<main><h2>The Office of the President leads the university's strategic vision and mission every day</h2>
    <p>Write to <a href="mailto:president@x.edu">president@x.edu</a></p>
    <p>Questions for the Center for Cybersecurity? centerforcybersecurity@x.edu</p></main>"""
    got = {r["email"]: r["label"] for r in heuristic.role_contacts(html, [])}
    assert got["president@x.edu"] == "President"
    assert got["centerforcybersecurity@x.edu"] == "Center for Cybersecurity"


def test_spelled_label():
    assert heuristic.spelled_label("campusrec", "Visit Campus Recreation now") == "Campus Recreation"
    assert heuristic.spelled_label("it", "Information Technology") is None  # too short to trust
    assert heuristic.spelled_label("helpdesk", "nothing here") is None


def test_keyword_reading_names_web_pages_by_their_heading():
    html = "<html><head><title>Data Policy 5.07 | X University</title></head><body><main><h1>5.07 Mass Email Policy</h1></main></body></html>"
    doc = heuristic.document_analysis("long one-line page text " * 50, "https://x.edu/it/data-507/", {}, html)
    assert doc.title == "5.07 Mass Email Policy"
    assert heuristic.html_title("<title>Help Desk – X University</title>") == "Help Desk"
    assert heuristic.html_title("") == ""
