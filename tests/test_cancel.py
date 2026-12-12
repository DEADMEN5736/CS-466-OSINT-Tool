"""Stopping a run: the stop flag, the places that honour it, the graph's ending, and the UI's Stop button."""

import threading
import time

import pytest
from streamlit.testing.v1 import AppTest

from osint import cancel, graph, jobs, llm
from osint.tools import crawler, search

from test_graph_e2e import SITE, FakeFetcher, offline  # noqa: F401  (fixture)
from test_jobs import APP


@pytest.fixture(autouse=True)
def fresh_flag():
    cancel.reset()
    yield
    cancel.reset()


def test_sleep_ends_early_when_the_run_is_stopped():
    threading.Timer(0.1, cancel.request).start()
    t0 = time.monotonic()
    with pytest.raises(cancel.RunCancelled):
        cancel.sleep(10)
    assert time.monotonic() - t0 < 2
    assert issubclass(cancel.RunCancelled, BaseException) and not issubclass(cancel.RunCancelled, Exception)


def test_requests_llm_calls_and_searches_stop(monkeypatch):
    cancel.request()
    with pytest.raises(cancel.RunCancelled):
        crawler.ScopedFetcher("x.edu")._throttle()          # every request to the target passes here
    monkeypatch.setattr(llm, "NO_LLM", False)
    monkeypatch.setattr(llm, "_cache_get", lambda schema, prompt: None)
    with pytest.raises(cancel.RunCancelled):
        llm.invoke_structured(llm.BaseModel, "prompt")
    monkeypatch.setenv("TAVILY_API_KEY", "t")
    with pytest.raises(cancel.RunCancelled):
        search.web_search("q")


def test_a_stopped_graph_run_ends_cleanly_without_a_report(offline, monkeypatch):
    pages = []

    class StoppedDuringCrawl(FakeFetcher):
        def fetch_page(self, url):
            pages.append(url)
            cancel.request()                                 # the user presses Stop mid-crawl
            cancel.check()                                   # what the real fetcher's _throttle does
            return super().fetch_page(url)

    monkeypatch.setattr(graph, "_fetcher", lambda scope: StoppedDuringCrawl())
    out = graph.run_streaming(graph.initial_state(None, None, authorized=True, website=SITE))
    assert out["status"] == "cancelled"
    assert not out.get("report_path") and not list(offline.glob("*.xlsx"))   # no report
    assert len(pages) == 1                                                       # nothing fetched after the stop
    assert cancel.MESSAGE in out["log"][-1] and out["target"]["website"] == SITE  # partial state kept


def test_stop_does_nothing_without_a_run():
    assert jobs.stop() is False and not cancel.requested()


def test_ui_stop_button_stops_the_run(monkeypatch):
    def fake_run(state, config=None, on_update=None):
        on_update("validate_input", {"log": ["Input accepted: website='www.x.edu'"]})
        try:
            while True:
                cancel.sleep(0.05)
        except cancel.RunCancelled:
            return {**state, "status": "cancelled", "employees": [{"name": "A B"}],
                    "log": ["Input accepted: website='www.x.edu'", cancel.MESSAGE]}

    monkeypatch.setattr(graph, "run_streaming", fake_run)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.checkbox[0].check()
    next(b for b in at.button if b.label == "Run reconnaissance").click()
    at.run()
    job = jobs.current()
    assert job and not job.done
    next(b for b in at.button if b.label == "■ Stop run").click()
    at.run()
    assert job.wait(5) and job.result["status"] == "cancelled"
    at.run()
    assert not at.exception
    assert any("Run stopped" in w.value for w in at.warning)
    assert not any(b.label == "■ Stop run" for b in at.button)
    assert not next(b for b in at.button if b.label == "Run reconnaissance").disabled


def test_run_returns_results_and_errors_and_keeps_context():
    import contextvars

    var = contextvars.ContextVar("var", default="unset")
    var.set("caller")
    assert cancel.run(lambda a, b=0: a + b, 2, b=3) == 5
    assert cancel.run(var.get) == "caller"                     # LangChain callbacks live in context variables
    with pytest.raises(ValueError):
        cancel.run(lambda: (_ for _ in ()).throw(ValueError("bad")))


def test_run_stops_waiting_for_a_blocking_call():
    release = threading.Event()
    threading.Timer(0.1, cancel.request).start()
    t0 = time.monotonic()
    with pytest.raises(cancel.RunCancelled):
        cancel.run(release.wait, 10)                              # e.g. a crt.sh lookup that takes 30 s
    assert time.monotonic() - t0 < 2
    release.set()


def test_a_target_request_in_flight_is_abandoned_and_audited(monkeypatch):
    from osint.audit import AUDIT

    AUDIT.reset()
    release = threading.Event()
    f = crawler.ScopedFetcher("x.edu")
    monkeypatch.setattr(f.session, "get", lambda url, **kw: release.wait(10))
    threading.Timer(0.1, cancel.request).start()
    with pytest.raises(cancel.RunCancelled):
        f._get_retrying("https://www.x.edu/slow", 0, timeout=5)
    release.set()
    assert [e["outcome"] for e in AUDIT.entries() if e["url"] == "https://www.x.edu/slow"] == ["abandoned"]


def test_ctrl_c_in_the_cli_stops_the_whole_run(offline, monkeypatch, capsys):
    import signal

    import main

    class InterruptedDuringCrawl(FakeFetcher):
        def fetch_page(self, url):
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)   # what pressing Ctrl+C does
            cancel.check()
            return super().fetch_page(url)

    monkeypatch.setattr(graph, "_fetcher", lambda scope: InterruptedDuringCrawl())
    monkeypatch.setattr(graph, "GRAPH", None)
    before = signal.getsignal(signal.SIGINT)
    code = main.main(["--website", SITE, "--authorized", "--max-pages", "4"])
    out = capsys.readouterr().out
    assert code == 130 and "[stop] Stopping the run" in out and "Run stopped: no report was written." in out
    assert not list(offline.glob("*.xlsx"))
    assert signal.getsignal(signal.SIGINT) is before and not cancel.requested()   # handler and flag restored


def test_second_ctrl_c_quits_at_once(monkeypatch):
    import signal

    import main

    seen = {}

    def fake_run(state, config=None, on_update=None):
        handler = signal.getsignal(signal.SIGINT)
        handler(signal.SIGINT, None)                                   # first: graceful stop requested
        seen["requested"] = cancel.requested()
        handler(signal.SIGINT, None)                                   # second: KeyboardInterrupt

    monkeypatch.setattr(main, "run_streaming", fake_run)
    with pytest.raises(KeyboardInterrupt):
        main.main(["--website", SITE, "--authorized"])
    assert seen["requested"] and not cancel.requested()
