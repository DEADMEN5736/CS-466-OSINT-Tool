"""Background runs for the Streamlit UI.

Streamlit re-runs the whole script whenever a widget changes, and a re-run stops the script that is
running. A reconnaissance run done inside the script (minutes of rate-limited crawling and LLM calls)
was therefore thrown away by any click: moving the page-budget slider, flipping a toggle, opening the
photo gallery of the previous result. Here the graph runs in a worker thread; the page only shows its
progress, so the analyst can keep using the app while it works.

One run at a time per process: the audit log, the LLM usage counters and the HTTP fetchers are
process-wide, so a second, overlapping run would reset the first one's audit log mid-run and mix up
the evidence that nothing out of scope was requested.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

from . import cancel


class Busy(RuntimeError):
    """Another run is still in progress in this process."""


@dataclass
class Job:
    id: str
    state: dict
    events: list[tuple[str, list[str]]] = field(default_factory=list)  # (node, log lines), in arrival order
    result: dict | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    thread: threading.Thread | None = None

    @property
    def done(self) -> bool:
        return self.finished is not None

    def elapsed(self) -> float:
        return (self.finished or time.time()) - self.started

    @property
    def stopping(self) -> bool:
        """Stop requested, run not finished yet."""
        return not self.done and cancel.requested()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the run is finished (for tests and scripts). True when it is."""
        if self.thread:
            self.thread.join(timeout)
        return self.done


_lock = threading.Lock()
_current: Job | None = None


def current() -> Job | None:
    """The latest job started in this process (finished or not)."""
    return _current


def running() -> Job | None:
    """The job still in progress, if any."""
    job = _current
    return job if job and not job.done else None


def stop() -> bool:
    """Ask the running job to stop (osint/cancel.py). False when nothing is running."""
    if not running():
        return False
    cancel.request()
    return True


def start(state: dict, runner: Callable[..., dict], *args, **kwargs) -> Job:
    """Run `runner(state, *args, on_update=..., **kwargs)` in a worker thread. Raises Busy.

    `runner` is graph.run_streaming (or a fake in tests); its node updates are collected in
    `job.events` for the page to show, and its return value becomes `job.result`."""
    global _current
    with _lock:
        if running():
            raise Busy("A reconnaissance run is already in progress in this app. Wait for it to finish: "
                       "the audit log and usage counters cover one run at a time.")
        job = Job(id=uuid.uuid4().hex[:8], state=state)
        _current = job
        cancel.reset()

    def on_update(node: str, delta: dict) -> None:
        job.events.append((node, list(delta.get("log") or [])))

    def work() -> None:
        try:
            job.result = runner(state, *args, on_update=on_update, **kwargs)
        except BaseException as e:  # a worker must always finish, or the app would stay "busy" forever
            job.result = {**state, "status": "failed", "errors": [f"Unexpected error: {type(e).__name__}: {e}"]}
        finally:
            job.finished = time.time()

    job.thread = threading.Thread(target=work, name=f"recon-{job.id}", daemon=True)
    job.thread.start()
    return job
