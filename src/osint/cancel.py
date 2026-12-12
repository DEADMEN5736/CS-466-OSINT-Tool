"""Stopping a run from the UI.

A run's worker thread cannot be killed, so the places where a run waits or reaches out (every request
to the target, every LLM call and its back-off, web searches, the geocoder's pause, archive retries,
identity look-ups, photo copies) check one flag and raise RunCancelled once it is set. Calls that can
block for long go through run(), which stops waiting for them the moment the flag is set, so a stop
takes effect within a fraction of a second.

RunCancelled is a BaseException, like KeyboardInterrupt, so the "log it and keep going" handlers in
the graph's nodes (`except Exception`) do not swallow it; graph.run_streaming turns it into a run with
status "cancelled" that keeps what was collected so far and writes no report.
"""

from __future__ import annotations

import contextvars
import threading
from typing import Callable, TypeVar

T = TypeVar("T")
MESSAGE = "Run stopped by the user."


class RunCancelled(BaseException):
    """The user stopped the run."""


_flag = threading.Event()


def request() -> None:
    """Ask the running workflow to stop at its next request, LLM call or wait."""
    _flag.set()


def reset() -> None:
    """Start of a run: forget an earlier stop request."""
    _flag.clear()


def requested() -> bool:
    return _flag.is_set()


def check() -> None:
    """Raise RunCancelled if a stop was requested."""
    if _flag.is_set():
        raise RunCancelled(MESSAGE)


def sleep(seconds: float) -> None:
    """time.sleep that ends early, raising RunCancelled, when the run is stopped."""
    if seconds > 0 and _flag.wait(seconds):
        raise RunCancelled(MESSAGE)
    check()


def run(fn: Callable[..., T], *args, **kwargs) -> T:
    """fn(*args, **kwargs), given up on as soon as the run is stopped.

    For calls that can block for long: a request to the target, crt.sh, the archive, the geocoder, an
    LLM call. The call runs in a helper thread (with the caller's context variables, so LangChain
    callbacks still work) while this thread waits for it or for a stop. On a stop it raises
    RunCancelled at once; the abandoned call finishes in the background (each has its own timeout)
    and its result is thrown away. A live test stopped during the crt.sh lookup took 15-25 s to end
    before this, because only the next request checked the flag."""
    check()
    box: dict = {}
    done = threading.Event()
    ctx = contextvars.copy_context()

    def call() -> None:
        try:
            box["value"] = ctx.run(fn, *args, **kwargs)
        except BaseException as e:  # handed to the caller below
            box["error"] = e
        finally:
            done.set()

    threading.Thread(target=call, name="stoppable-call", daemon=True).start()
    while not done.wait(0.2):
        if _flag.is_set():
            raise RunCancelled(MESSAGE)
    if "error" in box:
        raise box["error"]
    return box["value"]
