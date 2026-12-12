"""Removed pages that public web archives still serve (Internet Archive Wayback Machine).

Old staff directories, org charts and policy PDFs are often deleted from a site but stay readable at
web.archive.org, which an attacker can use exactly like the live page. This module:
  1. asks the Wayback CDX API (a third-party service - nothing is sent to the target) which
     people- and document-style URLs on the domain were ever archived, and
  2. lets the caller re-check a bounded sample of them on the live site (through the scoped,
     rate-limited fetcher) to see which ones are now gone.
"""

from __future__ import annotations

import json
import os
import re
import time
from urllib.parse import urlparse

import requests

from ..audit import AUDIT
from .. import cancel
from ..config import SETTINGS

CDX = "https://web.archive.org/cdx/search/cdx"
CHECK_LIMIT = int(os.getenv("OSINT_WAYBACK_CHECK", "12"))  # live re-checks per run; 0 disables the feature
FRESH_HOURS = 24       # reuse a listing this young without asking the archive again
STALE_DAYS = 7         # if the archive is down (it often answers 503), fall back to a listing this old
RETRY_WAIT = 5.0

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


def _cache_path(domain: str, limit: int):
    return SETTINGS.output_dir / "cache" / f"wayback_{re.sub(r'[^a-z0-9.-]', '_', domain.lower())}_{limit}.json"


def _cached_rows(domain: str, limit: int, max_age: float) -> list | None:
    try:
        data = json.loads(_cache_path(domain, limit).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data["rows"] if time.time() - data.get("ts", 0) <= max_age else None


def _fetch_rows(domain: str, limit: int, timeout: float) -> list:
    """The CDX listing, from a fresh cache, the API (one retry for 5xx/timeouts), or a stale cache."""
    fresh = _cached_rows(domain, limit, FRESH_HOURS * 3600)
    if fresh is not None:
        AUDIT.record("third-party", f"archived URLs for *.{domain}", "cache", service="Internet Archive (Wayback CDX)")
        return fresh
    params = {"url": domain, "matchType": "domain", "output": "json", "fl": "original,timestamp,mimetype",
              "collapse": "urlkey", "filter": "statuscode:200", "limit": str(limit)}
    last: Exception | None = None
    for attempt in range(2):
        if attempt:
            cancel.sleep(RETRY_WAIT)
        try:
            r = cancel.run(requests.get, CDX, params=params, headers={"User-Agent": SETTINGS.user_agent},
                           timeout=timeout)
            AUDIT.record("third-party", f"archived URLs for *.{domain}", f"HTTP {r.status_code}",
                         service="Internet Archive (Wayback CDX)")
            r.raise_for_status()
            rows = r.json()
        except (requests.RequestException, ValueError) as e:
            last = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and status < 500 and status != 429:
                break  # a 4xx won't change on retry
            continue
        try:
            path = _cache_path(domain, limit)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"ts": time.time(), "rows": rows}), encoding="utf-8")
        except OSError:
            pass
        return rows
    stale = _cached_rows(domain, limit, STALE_DAYS * 86400)
    if stale is not None:
        AUDIT.record("third-party", f"archived URLs for *.{domain}", "stale cache",
                     service="Internet Archive (Wayback CDX)", detail=str(last)[:120])
        return stale
    raise WaybackError(f"Wayback Machine lookup failed: {last}") from last


def archived_urls(domain: str, limit: int = 2000, timeout: float = 90) -> list[dict]:
    """People/document URLs on *.domain the Wayback Machine has captured: [{url, timestamp, kind, archive_url}]."""
    rows = _fetch_rows(domain, limit, timeout)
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
