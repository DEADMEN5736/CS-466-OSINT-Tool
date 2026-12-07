"""Offline tests for run-to-run comparison."""

import json

from osint.export import write_report
from osint.history import describe, diff_runs, previous_run


def test_diff_runs():
    old = {"saved_at": "2026-12-01T10:00:00",
           "employees": [{"name": "Dr. Jane Doe", "title": "Dean", "email": "jdoe@x.edu"}, {"name": "Bob Ray"}],
           "documents": [{"url": "https://x.edu/a.pdf"}],
           "email_security": {"spoofability": "high", "dmarc": {"policy": "none"}, "spf": {"all": "~all"},
                              "provider": "Google Workspace"}}
    new = {"employees": [{"name": "Jane Doe", "title": "Provost", "email": "jdoe@x.edu"}, {"name": "Ann Lee"}],
           "documents": [{"url": "https://x.edu/a.pdf"}, {"url": "https://x.edu/b.pdf"}],
           "email_security": {"spoofability": "low", "dmarc": {"policy": "reject"}, "spf": {"all": "~all"},
                              "provider": "Google Workspace"}}
    d = diff_runs(old, new)
    assert d["people_added"] == ["Ann Lee"] and d["people_removed"] == ["Bob Ray"]
    assert d["people_changed"] == [{"name": "Jane Doe", "field": "title", "old": "Dean", "new": "Provost"}]
    assert d["documents_added"] == ["https://x.edu/b.pdf"] and d["documents_removed"] == []
    assert {c["field"] for c in d["email_security_changes"]} == {"spoofability", "DMARC policy"}
    assert describe(d).startswith("Since 2026-12-01T10:00:00: +1 / -1 people")


def test_previous_run_picks_newest_same_domain(tmp_path):
    for name, dom, ts in [("a", "x.edu", "2026-01-01"), ("b", "x.edu", "2026-02-01"), ("c", "y.com", "2026-03-01")]:
        (tmp_path / f"osint_{name}.json").write_text(json.dumps({"scope_domain": dom, "saved_at": ts}))
    assert previous_run(tmp_path, "x.edu")["saved_at"] == "2026-02-01"
    assert previous_run(tmp_path, "z.org") is None


def test_changes_sheet(tmp_path):
    from openpyxl import load_workbook

    changes = diff_runs({"saved_at": "t0", "employees": [{"name": "Bob Ray"}]}, {"employees": [{"name": "Ann Lee"}]})
    p = write_report({"changes": changes, "employees": [], "summary": {}}, tmp_path / "r.xlsx")
    rows = list(load_workbook(p)["Changes"].iter_rows(values_only=True))
    assert ("Person added", "Ann Lee", None, None) in rows and ("Person removed", "Bob Ray", None, None) in rows


def test_diff_separates_turnover_from_crawl_coverage():
    ok = lambda *urls: [{"url": u, "status": "ok"} for u in urls]  # noqa: E731
    old = {"saved_at": "t0", "pages_visited": ok("https://x.edu/it/staff/", "https://x.edu/hr/staff"),
           "employees": [{"name": "Ann Lee", "source_url": "https://x.edu/it/staff/"},     # page re-read, gone
                         {"name": "Bob Ray", "source_url": "https://x.edu/hr/staff"}],     # page not re-read
           "documents": [{"url": "https://x.edu/a.pdf"}, {"url": "https://x.edu/b.pdf"}]}
    new = {"pages_visited": ok("https://x.edu/it/staff", "https://x.edu/alumni/team")
           + [{"url": "https://x.edu/a.pdf", "status": "error"}],
           "employees": [{"name": "Cy Dunn", "source_url": "https://x.edu/it/staff"},       # real new hire
                         {"name": "Di Fox", "source_url": "https://x.edu/alumni/team"}],    # page new this run
           "documents": []}
    d = diff_runs(old, new)
    assert d["people_removed"] == ["Ann Lee"] and d["people_not_rechecked"] == ["Bob Ray"]
    assert d["people_added"] == ["Cy Dunn"] and d["people_newly_covered"] == ["Di Fox"]
    assert d["documents_removed"] == ["https://x.edu/a.pdf"] and d["documents_not_rechecked"] == ["https://x.edu/b.pdf"]
    assert "1 on pages not re-checked" in describe(d)
