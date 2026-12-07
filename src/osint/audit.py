"""Audit log: every network request a run makes, as evidence that it stayed within scope.

Three kinds of entry:
  * target      - a request actually sent to the in-scope website (or answered from the local cache)
  * blocked     - a request the guards refused: out of scope, non-public host, robots.txt
  * third-party - a lookup at a public service about the organization (map, search, DNS, CT logs)

The log is per process and thread-safe (the graph runs two branches in parallel); `reset()` is
called at the start of each run.
"""

from __future__ import annotations

import threading
from datetime import datetime
from urllib.parse import urlparse


class AuditLog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: list[dict] = []

    def reset(self) -> None:
        with self._lock:
            self._entries = []

    def record(self, kind: str, url: str, outcome: str, detail: str = "", service: str = "") -> None:
        entry = {"time": datetime.now().isoformat(timespec="seconds"), "kind": kind,
                 "service": service or (urlparse(url).hostname or ""), "url": url[:500],
                 "outcome": outcome, "detail": detail[:300]}
        with self._lock:
            self._entries.append(entry)

    def entries(self) -> list[dict]:
        with self._lock:
            return list(self._entries)

    def summary(self, scope_domain: str | None = None) -> dict:
        es = self.entries()
        sent = [e for e in es if e["kind"] == "target" and e["outcome"] != "cache"]
        out = {
            "target_requests": len(sent),
            "from_cache": sum(1 for e in es if e["kind"] == "target" and e["outcome"] == "cache"),
            "blocked": sum(1 for e in es if e["kind"] == "blocked"),
            "third_party": sum(1 for e in es if e["kind"] == "third-party"),
        }
        if scope_domain:
            out["out_of_scope_sent"] = sum(1 for e in sent if not _in(e["url"], scope_domain))
        return out


def _in(url: str, scope: str) -> bool:
    """`scope` may list several domains, comma-separated."""
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in (x.strip().lower() for x in scope.split(",")) if d)


def describe(s: dict) -> str:
    text = (f"Audit: {s['target_requests']} requests sent to the target, {s['from_cache']} answered from cache, "
            f"{s['blocked']} blocked by guards, {s['third_party']} third-party lookups")
    if "out_of_scope_sent" in s:
        text += f"; {s['out_of_scope_sent']} out-of-scope requests sent"
    return text + "."


AUDIT = AuditLog()
