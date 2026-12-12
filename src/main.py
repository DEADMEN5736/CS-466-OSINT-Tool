"""Command-line entry point.

Usage (give any one of address, --company or --website; more narrows the match):
    python src/main.py "1501 W Bradley Ave, Peoria, IL 61625" --company "Bradley University" --authorized
    python src/main.py --company "Bradley University" --authorized
    python src/main.py --website bradley.edu --authorized
"""

from __future__ import annotations

import argparse
import signal
import sys

from osint import cancel
from osint.config import run_config, tracing_enabled
from osint.graph import initial_state, run_streaming


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252; LLM answers often contain characters like U+2011.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="LLM-powered OSINT recon: physical address -> Excel intel report")
    ap.add_argument("address", nargs="?", default=None, help="Street address of the target organization (optional)")
    ap.add_argument("--company", help="Company name (alone, or to pick the right tenant at an address)")
    ap.add_argument("--website", help="In-scope website from the engagement letter (skips guessing the target)")
    ap.add_argument("--no-llm", action="store_true",
                    help="Make no LLM calls: deterministic extraction, keyword document reading, factual summary")
    ap.add_argument("--extra-domain", action="append", default=[], dest="extra_domains",
                    help="Another domain the client owns, also in scope (repeatable)")
    ap.add_argument("--max-pages", type=int, default=None, help="Page budget for the crawl (default from config)")
    ap.add_argument("--authorized", action="store_true",
                    help="Confirm you are authorized to perform reconnaissance against this target")
    args = ap.parse_args(argv)
    if not (args.address or args.company or args.website):
        ap.error("give at least one of: an address, --company or --website")

    if args.no_llm:
        from osint import llm

        llm.NO_LLM = True
    state = initial_state(args.address, args.company, args.authorized, args.max_pages, args.website,
                          args.extra_domains)
    if tracing_enabled():
        print("[langsmith] tracing enabled - see https://smith.langchain.com", flush=True)

    def show(node: str, delta: dict) -> None:
        for line in delta.get("log", []):
            print(f"[{node}] {line}", flush=True)

    def on_interrupt(signum, frame) -> None:
        """First Ctrl+C: stop the whole run like the UI's Stop button (every worker thread stops at its next
        request, LLM call or wait). A plain KeyboardInterrupt only reached the main thread: the graph's
        other branch kept crawling, and Python waited for it before exiting. Second Ctrl+C: quit at once."""
        if cancel.requested():
            raise KeyboardInterrupt
        print()
        print("[stop] Stopping the run (no further requests). Press Ctrl+C again to quit at once.", flush=True)
        cancel.request()

    cancel.reset()
    previous = signal.signal(signal.SIGINT, on_interrupt)
    try:
        final = run_streaming(state, run_config(args.address, args.company), on_update=show)
    finally:
        signal.signal(signal.SIGINT, previous)
        stopped = cancel.requested()
        cancel.reset()
    if stopped or final.get("status") == "cancelled":
        print()
        print("Run stopped: no report was written.")
        return 130

    if final.get("errors"):
        print(f"\n{len(final['errors'])} warning(s)/error(s):")
        for e in final["errors"][:15]:
            print("  -", e[:200])
    if final.get("report_path"):
        print(f"\nReport: {final['report_path']}")
        if final.get("index_path"):
            print(f'Ask questions:  python src/ask.py --index "{final["index_path"]}"')
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
