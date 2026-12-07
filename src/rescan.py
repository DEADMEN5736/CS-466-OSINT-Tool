"""Scheduled re-scan with change alerts.

    python src/rescan.py --company "Bradley University" --website bradley.edu --authorized
    python src/rescan.py --website bradley.edu --authorized --print-schedule weekly

Runs the full workflow, compares the result with the previous scan of the same domain and, if
anything alert-worthy changed (osint/alerts.py), writes output/alerts/<domain>_<time>.md and posts
it to OSINT_ALERT_WEBHOOK when that is set. Exit code: 0 no changes, 3 changes alerted, 1 failure,
so schedulers and CI can react.

--print-schedule prints the Windows Task Scheduler (and cron) command to run it regularly. It does
not create the task: scheduling a recurring scan is the operator's decision, per engagement.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osint.alerts import WEBHOOK, alert_lines, post_webhook, write_alert  # noqa: E402
from osint.config import SETTINGS, run_config  # noqa: E402
from osint.graph import get_graph, initial_state  # noqa: E402
from osint.history import previous_run  # noqa: E402


def schedule_commands(argv: list[str], every: str) -> tuple[str, str]:
    """(schtasks command, crontab line) that re-run this script with the same target arguments."""
    script = Path(__file__).resolve()
    args = [a for a in argv if a not in ("--print-schedule", every)]
    py = sys.executable
    cmdline = f'"{py}" "{script}" ' + " ".join(f'"{a}"' if " " in a else a for a in args)
    sc = {"daily": "DAILY", "weekly": "WEEKLY /D MON", "monthly": "MONTHLY /D 1"}[every]
    schtasks = f'schtasks /Create /TN "OSINT rescan" /SC {sc} /ST 07:00 /TR "{cmdline.replace(chr(34), chr(92) + chr(34))}"'
    cron_when = {"daily": "0 7 * * *", "weekly": "0 7 * * 1", "monthly": "0 7 1 * *"}[every]
    cron = f"{cron_when} {shlex.quote(py)} {shlex.quote(str(script))} " + " ".join(shlex.quote(a) for a in args)
    return schtasks, cron


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description="Re-scan a target and alert on changes since the last scan")
    ap.add_argument("address", nargs="?", default=None)
    ap.add_argument("--company")
    ap.add_argument("--website")
    ap.add_argument("--no-llm", action="store_true",
                    help="Make no LLM calls: deterministic extraction, keyword document reading, factual summary")
    ap.add_argument("--extra-domain", action="append", default=[], dest="extra_domains",
                    help="Another domain the client owns, also in scope (repeatable)")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--authorized", action="store_true")
    ap.add_argument("--print-schedule", choices=["daily", "weekly", "monthly"],
                    help="Print the Task Scheduler / cron command for a recurring re-scan and exit")
    args = ap.parse_args(argv)
    if not (args.address or args.company or args.website):
        ap.error("give at least one of: an address, --company or --website")
    if args.print_schedule:
        schtasks, cron = schedule_commands(argv, args.print_schedule)
        print("Windows Task Scheduler (run in PowerShell or cmd):\n  " + schtasks)
        print("cron (Linux/macOS, crontab -e):\n  " + cron)
        print("Set OSINT_ALERT_WEBHOOK in .env to get alerts in chat.")
        return 0

    if args.no_llm:
        from osint import llm

        llm.NO_LLM = True
    state = initial_state(args.address, args.company, args.authorized, args.max_pages, args.website,
                          args.extra_domains)
    final = get_graph().invoke(state, run_config(args.address, args.company))
    if final.get("status") == "failed" or not final.get("report_path"):
        print("Re-scan failed:", "; ".join(final.get("errors", [])[:5]))
        return 1
    old = previous_run(SETTINGS.output_dir, final.get("scope_domain", ""), exclude=Path(final["report_path"]).with_suffix(".json"))
    lines = alert_lines(final.get("changes") or {}, old, final)
    print(f"Report: {final['report_path']}")
    if not old:
        print("First scan of this domain: baseline saved, nothing to compare yet.")
        return 0
    if not lines:
        print("No alert-worthy changes since the previous scan.")
        return 0
    path = write_alert(SETTINGS.output_dir, final, lines)
    print(f"{len(lines)} change(s) - alert written to {path}")
    for line in lines:
        print("  - " + line)
    if WEBHOOK:
        print("Webhook:", "sent" if post_webhook(path.read_text(encoding="utf-8")) else "FAILED")
    return 3


if __name__ == "__main__":
    sys.exit(main())
