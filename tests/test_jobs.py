"""Background runs: the UI's run survives page re-runs, and only one run happens at a time."""

import threading
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from osint import jobs

APP = str(Path(__file__).resolve().parents[1] / "src" / "app.py")


@pytest.fixture(autouse=True)
def _no_leftover_job(monkeypatch):
    monkeypatch.setattr(jobs, "_current", None)


def test_job_collects_updates_and_result():
    def runner(state, config, on_update):
        on_update("validate_input", {"log": ["Input accepted"]})
        on_update("geocode", {})
        return {**state, "status": "ok", "config": config}

    job = jobs.start({"address": "1 Main St"}, runner, {"run_name": "t"})
    assert job.wait(5)
    assert job.events == [("validate_input", ["Input accepted"]), ("geocode", [])]
    assert job.result == {"address": "1 Main St", "status": "ok", "config": {"run_name": "t"}}
    assert jobs.running() is None and jobs.current() is job


def test_only_one_run_at_a_time():
    release = threading.Event()

    def slow(state, on_update):
        release.wait(5)
        return {"status": "ok"}

    first = jobs.start({}, slow)
    try:
        assert jobs.running() is first
        with pytest.raises(jobs.Busy):
            jobs.start({}, slow)
    finally:
        release.set()
        first.wait(5)
    second = jobs.start({}, lambda state, on_update: {"status": "ok"})   # free again once finished
    assert second.wait(5)


def test_a_crashing_runner_still_finishes_the_job():
    def boom(state, on_update):
        raise KeyboardInterrupt("stop")   # even BaseExceptions must not leave the app 'busy' forever

    job = jobs.start({"address": "x"}, boom)
    assert job.wait(5)
    assert job.result["status"] == "failed" and "KeyboardInterrupt" in job.result["errors"][0]
    assert jobs.running() is None


def test_ui_runs_in_the_background_and_shows_the_result(monkeypatch):
    from osint import graph

    gate = threading.Event()

    def fake_run(state, config=None, on_update=None):
        on_update("validate_input", {"log": ["Input accepted: address='1501 W Bradley Ave'"]})
        gate.wait(5)
        return {**state, "status": "failed", "errors": ["Stopped by the test"],
                "log": ["Input accepted: address='1501 W Bradley Ave'", "Run stopped - see errors."]}

    monkeypatch.setattr(graph, "run_streaming", fake_run)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.checkbox[0].check()
    next(b for b in at.button if b.label == "Run reconnaissance").click()
    at.run()
    assert not at.exception
    job = jobs.current()
    assert job and not job.done
    assert any("Input accepted" in m.value for m in at.markdown)            # live progress box
    assert next(b for b in at.button if b.label == "Run reconnaissance").disabled
    assert at.toggle(key="no_llm").disabled                                    # mode can't flip mid-run
    at.slider[0].set_value(10)                                                 # a click that used to abort the run
    at.run()
    assert not job.done and jobs.running() is job
    gate.set()
    assert job.wait(5)
    at.run()
    assert not at.exception
    assert any("Stopped by the test" in m.value for m in at.markdown)
    assert any(e.label.startswith("Run log") for e in at.expander)
    assert not next(b for b in at.button if b.label == "Run reconnaissance").disabled
