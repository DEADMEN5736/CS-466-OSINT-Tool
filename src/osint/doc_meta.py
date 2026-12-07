"""Document metadata extraction (FOCA-style), deterministic and offline.

PDF info dictionaries frequently leak internal usernames / real names (Author, Last-Modified-By),
the software and versions used to produce them (Creator, Producer) and timestamps. Those are
useful to an assessor (username format, patch level of office software) and easy to scrub.
"""

from __future__ import annotations

import io
import re
from datetime import datetime

USERNAME_RE = re.compile(r"^[a-z][a-z0-9._-]{1,30}$", re.I)
VERSION_RE = re.compile(r"\d+(?:\.\d+)+|\b(?:19|20)\d{2}\b")


def _pdf_date(v) -> str | None:
    """'D:20240112093000-06'00'' -> '2024-01-12 09:30'."""
    if not v:
        return None
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    m = re.match(r"D?:?(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?", str(v))
    if not m:
        return str(v)
    y, mo, d, h, mi = (g or "00" for g in m.groups())
    out = f"{y}-{mo if mo != '00' else '01'}-{d if d != '00' else '01'}"
    return out + (f" {h}:{mi}" if h != "00" or mi != "00" else "")


def pdf_metadata(raw: bytes) -> dict:
    """Return {author, creator, producer, title, created, modified} (missing -> None). Never raises."""
    try:
        from pypdf import PdfReader

        info = PdfReader(io.BytesIO(raw)).metadata or {}
    except Exception:
        return {}
    get = lambda k: (str(info.get(k)).strip() or None) if info.get(k) else None  # noqa: E731
    return {
        "author": get("/Author"),
        "creator": get("/Creator"),
        "producer": get("/Producer"),
        "title": get("/Title"),
        "created": _pdf_date(info.get("/CreationDate")),
        "modified": _pdf_date(info.get("/ModDate")),
    }


def classify_author(author: str | None) -> str | None:
    """'username' for account-like values (jsmith, j.smith), 'person' for real names, else None."""
    if not author:
        return None
    a = author.strip()
    if USERNAME_RE.match(a) and " " not in a:
        return "username"
    first_last = re.fullmatch(r"[A-Z][a-zA-Z'.-]+(?:\s+[A-Z][a-zA-Z'.-]+){1,3}", a)
    last_first = re.fullmatch(r"[A-Z][a-zA-Z'.-]+,\s*[A-Z][a-zA-Z'.-]+(?:\s+[A-Z]\.?)?", a)
    if first_last or last_first:
        return "person"
    return None


def normalize_author(author: str) -> str:
    """'Zuercher, Tracy' -> 'Tracy Zuercher'."""
    if "," in author:
        last, first = (x.strip() for x in author.split(",", 1))
        return f"{first} {last}"
    return author.strip()


def summarize_metadata(docs: list[dict]) -> dict:
    """Aggregate metadata across documents: authors (by kind) and software with versions."""
    usernames, people, software = set(), set(), set()
    for d in docs:
        meta = d.get("metadata") or {}
        for field in ("author", "last_modified_by"):  # Office files record both
            kind = classify_author(meta.get(field))
            if kind == "username":
                usernames.add(meta[field])
            elif kind == "person":
                people.add(normalize_author(meta[field]))
        for k in ("creator", "producer"):
            if meta.get(k) and VERSION_RE.search(meta[k]):
                software.add(meta[k])
    return {"usernames": sorted(usernames), "authors": sorted(people), "software": sorted(software)}
