"""Offline unit tests (no network / API keys needed):  pytest -q"""

from openpyxl import load_workbook

from osint import analysis
from osint.export import write_report
from osint.graph import (
    route_after_discover,
    route_after_geocode,
    route_after_resolve,
    validate_input,
)
from osint.models import Employee, TargetCompany
from osint.tools.crawler import (
    OutOfScopeError,
    ScopedFetcher,
    html_to_text,
    in_scope,
    parse_sitemap,
    pick_diverse,
    registered_domain,
    score_url,
    PEOPLE_KEYWORDS,
    DOC_KEYWORDS,
)


# ---------- scope guardrail ----------

def test_registered_domain():
    assert registered_domain("https://www.cs.bradley.edu/x") == "bradley.edu"
    assert registered_domain("https://shop.example.co.uk/") == "example.co.uk"


def test_in_scope():
    assert in_scope("https://www.bradley.edu/a", "bradley.edu")
    assert in_scope("https://bradley.edu/", "bradley.edu")
    assert not in_scope("https://bradley.edu.evil.com/", "bradley.edu")
    assert not in_scope("https://notbradley.edu/", "bradley.edu")
    assert not in_scope("mailto:a@bradley.edu", "bradley.edu")


def test_fetcher_blocks_out_of_scope_before_network():
    f = ScopedFetcher("bradley.edu")
    try:
        f.get("https://www.google.com/")
        assert False, "should have raised"
    except OutOfScopeError:
        pass
    assert f.requests_made == 0


# ---------- crawling helpers ----------

def test_html_to_text_strips_nav_and_keeps_mailto():
    html = """<html><body><nav>MENU</nav><main><h1>Jane Doe</h1><p>Professor</p>
              <a href="mailto:jdoe@x.edu">email</a><a href="/staff/">Staff</a></main>
              <footer>FOOTER</footer></body></html>"""
    text, links = html_to_text(html, "https://x.edu/page")
    assert "Jane Doe" in text and "mailto:jdoe@x.edu" in text
    assert "MENU" not in text and "FOOTER" not in text
    assert "https://x.edu/staff/" in links


def test_parse_sitemap_index_and_urlset():
    idx = "<sitemapindex><sitemap><loc>https://x.edu/a.xml</loc></sitemap></sitemapindex>"
    assert parse_sitemap(idx) == (["https://x.edu/a.xml"], [])
    us = "<urlset><url><loc>https://x.edu/p</loc></url></urlset>"
    assert parse_sitemap(us) == ([], ["https://x.edu/p"])


def test_scoring_and_diversity():
    assert score_url("https://x.edu/staff-directory/", PEOPLE_KEYWORDS) > score_url("https://x.edu/news/", PEOPLE_KEYWORDS)
    assert score_url("https://x.edu/hr/employee-handbook.pdf", DOC_KEYWORDS) >= 10
    urls = [(10, f"https://x.edu/faculty-staff/p{i}/") for i in range(10)] + [(5, "https://x.edu/about/leadership/")]
    picked = pick_diverse(urls, 6, per_section=3)
    assert sum("faculty-staff" in u for u in picked) == 3
    assert "https://x.edu/about/leadership/" in picked


# ---------- hallucination guard & email format ----------

def test_verify_contact_drops_invented_values():
    page = "Amy Bacon, Associate Professor. (309) 677-2587 akbacon@bradley.edu"
    assert analysis.verify_contact("akbacon@bradley.edu", "309-677-2587", page) == ("akbacon@bradley.edu", "309-677-2587")
    assert analysis.verify_contact("amy.bacon@bradley.edu", "309-555-0000", page) == (None, None)


def test_infer_email_format():
    pairs = [("Jane Doe", "jdoe@x.com"), ("John Smith", "jsmith@x.com"), ("Ann Lee", "ann.lee@x.com")]
    fmt = analysis.infer_email_format(pairs)
    assert fmt["pattern"] == "flast" and fmt["matches"] == 2 and fmt["tested"] == 3
    assert fmt["domain"] == "x.com"


def test_infer_email_format_with_middle_initial():
    fmt = analysis.infer_email_format([("Amy Bacon", "akbacon@bradley.edu"), ("Dr. Bob Jones", "bqjones@bradley.edu")])
    assert fmt["pattern"] == "fmlast"


def test_infer_email_format_empty():
    assert analysis.infer_email_format([])["pattern"] is None


# ---------- pydantic models ----------

def test_employee_email_validation():
    assert Employee(name="  Jane   Doe ", email="mailto:JDoe@X.com").email == "jdoe@x.com"
    assert Employee(name="Jane Doe", email="not-an-email").email is None
    assert Employee(name="  Jane   Doe ").name == "Jane Doe"
    assert Employee(name="Allison Krone ’18").name == "Allison Krone"


def test_target_website_normalized():
    assert TargetCompany(name="X", website="www.x.com").website == "https://www.x.com"


# ---------- graph guardrails / routing ----------

def test_validate_input_rejects_unauthorized_and_bad_input():
    assert validate_input({"address": "1501 W Bradley Ave", "authorized": False})["status"] == "failed"
    assert validate_input({"address": "", "authorized": True})["status"] == "failed"
    assert validate_input({"address": "https://evil.com", "authorized": True})["status"] == "failed"


def test_routing():
    assert route_after_geocode({"target": {"website": "https://x.com"}}) == "discover"
    assert route_after_geocode({"location": {}, "company_name": None}) == "fail"
    assert route_after_geocode({"location": {"lat": 1}, "company_name": None}) == "resolve_target"
    assert route_after_resolve({"target": {"website": None}}) == "fail"
    assert route_after_discover({"people_urls": [], "doc_urls": []}) == "summarize"
    assert route_after_discover({"people_urls": ["a"], "doc_urls": []}) == ["extract_people", "analyze_documents"]


# ---------- excel export ----------

def test_write_report(tmp_path):
    state = {
        "address": "1 Main St", "target": {"name": "X Corp", "website": "https://x.com"}, "scope_domain": "x.com",
        "employees": [{"name": "Jane Doe", "title": "CEO", "department": None, "email": "jdoe@x.com",
                       "phone": None, "location": None, "source_url": "https://x.com/team"}],
        "role_contacts": [], "documents": [], "pages_visited": [], "errors": [],
        "summary": {"executive_summary": "ok", "email_format": "flast", "key_risks": [], "recommendations": []},
    }
    p = write_report(state, tmp_path / "r.xlsx")
    wb = load_workbook(p)
    assert wb.sheetnames == ["Summary", "Employees", "Role Contacts", "Org Social Accounts", "Documents", "Crawl Log"]
    assert wb["Employees"]["A2"].value == "Jane Doe"


# ---------- RAG chunking ----------

def test_chunk_corpus_metadata_and_dedup():
    from osint.rag import chunk_corpus

    corpus = [
        {"url": "https://x.edu/handbook.pdf", "title": "Handbook", "kind": "document", "text": "Policy text. " * 300},
        {"url": "https://x.edu/handbook.pdf", "title": "dup", "kind": "document", "text": "Policy text. " * 300},
        {"url": "https://x.edu/tiny", "title": "tiny", "kind": "page", "text": "too short"},
    ]
    docs = chunk_corpus(corpus)
    assert len(docs) > 1
    assert {d.metadata["source"] for d in docs} == {"https://x.edu/handbook.pdf"}
    assert all(len(d.page_content) <= 1000 for d in docs)
    assert docs[0].metadata["title"] == "Handbook"
