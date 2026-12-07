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


def diff_runs(old: dict, new: dict) -> dict:
    """People added/removed/changed, documents added/removed, and email-security changes."""
    old_people = {person_key(p["name"]): p for p in old.get("employees", [])}
    new_people = {person_key(p["name"]): p for p in new.get("employees", [])}
    added = [new_people[k]["name"] for k in new_people.keys() - old_people.keys()]
    removed = [old_people[k]["name"] for k in old_people.keys() - new_people.keys()]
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
    return {
        "previous_saved_at": old.get("saved_at"),
        "people_added": sorted(added), "people_removed": sorted(removed), "people_changed": changed,
        "documents_added": sorted(new_docs.keys() - old_docs.keys()),
        "documents_removed": sorted(old_docs.keys() - new_docs.keys()),
        "email_security_changes": sec_changes,
    }


def describe(diff: dict) -> str:
    return (f"Since {diff['previous_saved_at']}: +{len(diff['people_added'])} / -{len(diff['people_removed'])} people, "
            f"{len(diff['people_changed'])} changed fields, +{len(diff['documents_added'])} / "
            f"-{len(diff['documents_removed'])} documents, {len(diff['email_security_changes'])} email-security changes.")
