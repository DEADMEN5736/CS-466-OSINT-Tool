"""Removed pages that public web archives still serve (Internet Archive Wayback Machine).

Old staff directories, org charts and policy PDFs are often deleted from a site but stay readable at
web.archive.org, which an attacker can use exactly like the live page. This module:
  1. asks the Wayback CDX API (a third-party service - nothing is sent to the target) which
     people- and document-style URLs on the domain were ever archived, and
  2. lets the caller re-check a bounded sample of them on the live site (through the scoped,
     rate-limited fetcher) to see which ones are now gone.
"""

from __future__ import annotations

import os
import re
from urllib.parse import urlparse

import requests

from ..audit import AUDIT
from ..config import SETTINGS

CDX = "https://web.archive.org/cdx/search/cdx"
CHECK_LIMIT = int(os.getenv("OSINT_WAYBACK_CHECK", "12"))  # live re-checks per run; 0 disables the feature

PEOPLE = re.compile(r"(staff|directory|faculty|people|team|leadership|our-?team|org-?chart|organi[sz]ational-chart|"
                    r"contact-us|administration)", re.I)
DOCS = re.compile(r"(\.pdf|\.docx?|\.xlsx?|\.pptx?)$|(handbook|policy|policies|procedure|manual|guide|org-?chart)",
                  re.I)


class WaybackError(RuntimeError):
    pass


def _norm(url: str) -> str:
    p = urlparse(url)
    host = (p.hostname or "").lower()
    return f"https://{host}{p.path.rstrip('/') or '/'}"


def classify(url: str) -> str | None:
    path = urlparse(url).path
    if DOCS.search(path):
        return "document"
    if PEOPLE.search(path):
        return "people"
    return None


def archived_urls(domain: str, limit: int = 2000, timeout: float = 90) -> list[dict]:
    """People/document URLs on *.domain the Wayback Machine has captured: [{url, timestamp, kind, archive_url}]."""
    params = {"url": domain, "matchType": "domain", "output": "json", "fl": "original,timestamp,mimetype",
              "collapse": "urlkey", "filter": "statuscode:200", "limit": str(limit)}
    try:
        r = requests.get(CDX, params=params, headers={"User-Agent": SETTINGS.user_agent}, timeout=timeout)
        AUDIT.record("third-party", f"archived URLs for *.{domain}", f"HTTP {r.status_code}",
                     service="Internet Archive (Wayback CDX)")
        r.raise_for_status()
        rows = r.json()
    except (requests.RequestException, ValueError) as e:
        raise WaybackError(f"Wayback Machine lookup failed: {e}") from e
    seen, out = set(), []
    for row in rows[1:] if rows and rows[0] and rows[0][0] == "original" else rows:
        url, ts = row[0], row[1]
        host = (urlparse(url).hostname or "").lower()
        if not (host == domain or host.endswith("." + domain)):
            continue
        kind = classify(url)
        key = _norm(url)
        if kind and key not in seen:
            seen.add(key)
            out.append({"url": key, "timestamp": ts, "kind": kind,
                        "archive_url": f"https://web.archive.org/web/{ts}/{url}"})
    return out


SENSITIVE = re.compile(r"(handbook|polic|procedure|manual|org-?chart|directory|staff|employee|personnel|"
                       r"password|vpn|remote|help-?desk|helpdesk|security|\bit\b|technology|\bhr\b|human-?resources|"
                       r"payroll|finance|purchasing|emergency|phone)", re.I)


def is_sensitive(url: str) -> bool:
    return bool(SENSITIVE.search(urlparse(url).path.replace("_", "-")))


def pick_for_check(archived: list[dict], n: int = CHECK_LIMIT) -> list[dict]:
    """Security-relevant names first (handbooks, policies, directories, IT/HR), then documents before
    pages, oldest captures first (the likeliest to be gone); one entry per file name."""
    ranked = sorted(archived, key=lambda a: (not is_sensitive(a["url"]), a["kind"] != "document", a["timestamp"]))
    out, names = [], set()
    for a in ranked:
        name = re.sub(r"\d{4}", "", urlparse(a["url"]).path.rsplit("/", 1)[-1].lower())
        if name and name in names:
            continue
        names.add(name)
        out.append(a)
        if len(out) >= max(0, n):
            break
    return out


def check_removed(fetcher, candidates: list[dict]) -> list[dict]:
    """Re-fetch each candidate on the live site; returns them with status 'removed', 'live' or 'unknown'."""
    from .crawler import FetchError, OutOfScopeError

    out = []
    for c in candidates:
        try:
            fetcher.get(c["url"])
            status = "live"
        except FetchError as e:
            status = "removed" if re.search(r"\b(404|410)\b", str(e)) else "unknown"
        except OutOfScopeError:
            status = "unknown"
        out.append({**c, "status": status})
    return out
