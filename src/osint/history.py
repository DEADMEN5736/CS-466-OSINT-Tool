"""Compare a run with the previous saved run of the same domain ("what changed since last scan?")."""

from __future__ import annotations

import json
from pathlib import Path

from .analysis import person_key

TRACKED_FIELDS = ("title", "department", "email", "phone")


def previous_run(output_dir: Path, scope_domain: str, exclude: Path | None = None) -> dict | None:
    """Newest saved run JSON for the same domain (excluding `exclude`)."""
    best, best_ts = None, ""
    for f in Path(output_dir).glob("osint_*.json"):
        if exclude and f.resolve() == Path(exclude).resolve():
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if d.get("scope_domain") == scope_domain and d.get("saved_at", "") > best_ts:
            best, best_ts = d, d.get("saved_at", "")
    return best


def _norm(url: str | None) -> str:
    return (url or "").rstrip("/").lower()


def _crawled(run: dict) -> set[str] | None:
    """URLs a run actually read (None for old runs that did not record pages_visited)."""
    visited = run.get("pages_visited")
    if not visited:
        return None
    return {_norm(p["url"]) for p in visited if p.get("status") == "ok"}


def diff_runs(old: dict, new: dict) -> dict:
    """People added/removed/changed, documents added/removed, and email-security changes.

    A crawl only covers part of a site, and two runs may pick different pages. So a person
    counts as *removed* only if their source page was read again and they are no longer on it,
    and *added* only if their page was also read last time. Everyone else is reported as
    'not re-checked' / 'newly covered' instead of as staff turnover.
    """
    old_people = {person_key(p["name"]): p for p in old.get("employees", [])}
    new_people = {person_key(p["name"]): p for p in new.get("employees", [])}
    old_seen, new_seen = _crawled(old), _crawled(new)

    def checked(person: dict, seen: set[str] | None) -> bool:
        return seen is None or not person.get("source_url") or _norm(person["source_url"]) in seen

    added, newly_covered, removed, not_rechecked = [], [], [], []
    for k in new_people.keys() - old_people.keys():
        p = new_people[k]
        (added if checked(p, old_seen) else newly_covered).append(p["name"])
    for k in old_people.keys() - new_people.keys():
        p = old_people[k]
        (removed if checked(p, new_seen) else not_rechecked).append(p["name"])
    changed = []
    for k in new_people.keys() & old_people.keys():
        for field in TRACKED_FIELDS:
            a, b = old_people[k].get(field), new_people[k].get(field)
            if a and b and a != b:
                changed.append({"name": new_people[k]["name"], "field": field, "old": a, "new": b})
    old_docs = {d["url"]: d for d in old.get("documents", [])}
    new_docs = {d["url"]: d for d in new.get("documents", [])}
    sec_changes = []
    o, n = old.get("email_security") or {}, new.get("email_security") or {}
    if o and n:
        for label, path in (("spoofability", ("spoofability",)), ("DMARC policy", ("dmarc", "policy")),
                            ("SPF all", ("spf", "all")), ("mail provider", ("provider",))):
            a, b = o, n
            for key in path:
                a, b = (a or {}).get(key), (b or {}).get(key)
            if a != b:
                sec_changes.append({"field": label, "old": a, "new": b})
    # a document is only "removed" if this run tried to fetch it again and failed
    failed = {_norm(p["url"]) for p in new.get("pages_visited") or [] if p.get("status") == "error"}
    gone = old_docs.keys() - new_docs.keys()
    docs_removed = sorted(u for u in gone if new_seen is None or _norm(u) in failed)
    return {
        "previous_saved_at": old.get("saved_at"),
        "people_added": sorted(added), "people_removed": sorted(removed), "people_changed": changed,
        "people_newly_covered": sorted(newly_covered), "people_not_rechecked": sorted(not_rechecked),
        "documents_added": sorted(new_docs.keys() - old_docs.keys()),
        "documents_removed": docs_removed,
        "documents_not_rechecked": sorted(u for u in gone if u not in docs_removed),
        "email_security_changes": sec_changes,
    }


def describe(diff: dict) -> str:
    extra = []
    if diff.get("people_newly_covered") or diff.get("people_not_rechecked"):
        extra.append(f"{len(diff.get('people_newly_covered', []))} people on newly crawled pages, "
                     f"{len(diff.get('people_not_rechecked', []))} on pages not re-checked")
    return (f"Since {diff['previous_saved_at']}: +{len(diff['people_added'])} / -{len(diff['people_removed'])} people, "
            f"{len(diff['people_changed'])} changed fields, +{len(diff['documents_added'])} / "
            f"-{len(diff['documents_removed'])} documents, {len(diff['email_security_changes'])} email-security changes"
            + (f" ({'; '.join(extra)})" if extra else "") + ".")
