import rescan
from osint import alerts

OLD = {"summary": {"findings": [{"title": "Predictable email address format", "severity": "low"}]}}
NEW = {"target": {"name": "X U"}, "scope_domain": "x.edu", "report_path": "r.xlsx",
       "summary": {"findings": [{"title": "Predictable email address format", "severity": "medium"},
                                {"title": "Public DNS reveals internal IP addresses", "severity": "low"}]}}
CHANGES = {"people_added": ["Ann Lee"], "people_removed": [], "documents_added": ["https://x.edu/h.pdf"],
           "people_changed": [{"name": "Bo Ng", "field": "phone", "old": "1", "new": "2"}],
           "email_security_changes": [{"field": "dmarc policy", "old": "none", "new": "reject"}]}


def test_alert_lines():
    lines = alerts.alert_lines(CHANGES, OLD, NEW)
    assert "New staff listed (1): Ann Lee" in lines
    assert "Changed phone for Bo Ng: 1 -> 2" in lines
    assert "Email security dmarc policy: none -> reject" in lines
    assert "Severity up (low -> medium): Predictable email address format" in lines
    assert "New finding [low]: Public DNS reveals internal IP addresses" in lines
    assert alerts.alert_lines({}, NEW, NEW) == []                       # nothing changed: no alert


def test_write_alert_and_webhook(tmp_path, monkeypatch):
    path = alerts.write_alert(tmp_path, NEW, ["New staff listed (1): Ann Lee"])
    assert path.parent.name == "alerts" and "- New staff listed (1): Ann Lee" in path.read_text(encoding="utf-8")
    sent = []

    class R:
        status_code = 200
    monkeypatch.setattr(alerts.requests, "post", lambda url, data, headers, timeout: sent.append(url) or R())
    assert alerts.post_webhook("hi", "https://hooks.example/abc") and sent == ["https://hooks.example/abc"]
    assert alerts.post_webhook("hi", "") is False


def test_schedule_commands_keep_target_arguments():
    schtasks, cron = rescan.schedule_commands(["--company", "X University", "--authorized",
                                               "--print-schedule", "weekly"], "weekly")
    assert schtasks.startswith('schtasks /Create /TN "OSINT rescan" /SC WEEKLY /D MON')
    assert "X University" in schtasks and "--print-schedule" not in schtasks
    assert cron.startswith("0 7 * * 1 ") and "'X University'" in cron


def test_rescan_exit_codes(monkeypatch, tmp_path):
    final = {**NEW, "changes": CHANGES, "status": "ok"}
    monkeypatch.setattr(rescan, "get_graph", lambda: type("G", (), {"invoke": lambda self, s, c: final})())
    monkeypatch.setattr(rescan, "SETTINGS", type("S", (), {"output_dir": tmp_path})())
    monkeypatch.setattr(rescan, "WEBHOOK", "")
    monkeypatch.setattr(rescan, "previous_run", lambda *a, **k: OLD)
    assert rescan.main(["--website", "x.edu", "--authorized"]) == 3
    assert list((tmp_path / "alerts").glob("x_edu_*.md"))
    monkeypatch.setattr(rescan, "previous_run", lambda *a, **k: None)   # first scan: baseline only
    assert rescan.main(["--website", "x.edu", "--authorized"]) == 0
    monkeypatch.setattr(rescan, "get_graph", lambda: type("G", (), {
        "invoke": lambda self, s, c: {"status": "failed", "errors": ["boom"]}})())
    assert rescan.main(["--website", "x.edu", "--authorized"]) == 1
