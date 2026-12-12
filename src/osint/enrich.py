"""Profile-page enrichment: pull a person's email/phone from their own profile page, without an LLM.

Listing pages often show only name + title; the linked profile page carries the contact details.
Extraction is deterministic and conservative (precision over recall):
  * email  - must be on the target's domain and built from the person's name (analysis.email_name_score:
             jdoe, jane.doe, akbacon...; a short surname inside another word does not count)
  * phone  - the phone number closest to that email (or to the person's name) on the page; numbers
             labelled as a fax are skipped
"""

from __future__ import annotations

import re
import unicodedata

from .analysis import email_name_score, emails_in, is_fax, normalize_phone, person_key
from .media import _name_tokens

PHONE_RE = re.compile(r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}\b")


def _fold(text: str) -> str:
    """Lower-case ASCII copy of `text` of the same length (é -> e, an em dash -> space).

    Positions in it are positions in `text`. (The name used to be looked up in a copy with such
    characters removed, and that position used in the original: on a page with many dashes or curly
    quotes before the name, the "nearest phone" was measured from the wrong place.)"""
    out = []
    for c in text:
        a = unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode()[:1] if ord(c) > 127 else c
        out.append(a.lower() if a else " ")
    return "".join(out)


def _name_position(folded: str, tokens: tuple[str, str]) -> int:
    """Where the person's surname is on the page: preferably right after their first name."""
    first, last = (re.escape(t) for t in tokens)
    m = re.search(rf"\b{first}\b.{{0,40}}?\b({last})\b", folded, re.S) or re.search(rf"\b({last})\b", folded)
    return m.start(1) if m else -1


def extract_profile_contacts(text: str, name: str, scope_domain: str) -> tuple[str | None, str | None]:
    """Return (email, phone) for `name` from a profile page's text, or Nones if not confident."""
    tokens = _name_tokens(name)
    if not tokens:
        return None, None
    lowered = _fold(text)
    from .tools.crawler import scope_domains

    domains = scope_domains(scope_domain)  # a scope can list several domains: "x.edu,xathletics.com"
    emails = [e for e in emails_in(text)
              if any(e.split("@", 1)[1] == d or e.split("@", 1)[1].endswith("." + d) for d in domains)]
    # the best-matching address; among equals, the one the page shows first
    best = max(emails, key=lambda e: (email_name_score(e, name), -lowered.find(e)), default=None)
    email = best if best and email_name_score(best, name) >= 2 else None

    anchor = lowered.find(email) if email else _name_position(lowered, tokens)
    phone = None
    if anchor >= 0:
        best = None
        for m in PHONE_RE.finditer(text):
            if is_fax(text, m.start(), m.end()):
                continue
            dist = abs(m.start() - anchor)
            if dist <= 250 and (best is None or dist < best[0]):
                best = (dist, m.group(0).strip())
        phone = best[1] if best else None
    return email, phone


MERGE_LIST_FIELDS = ("social_links",)


def merge_people(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """LangGraph reducer for `employees`: merge records by name instead of appending duplicates.

    Empty fields are filled from the newer record; list fields are unioned. Existing non-empty
    values are never overwritten, so enrichment can only add information.
    """
    out = [dict(p) for p in (existing or [])]
    index = {person_key(p["name"]): i for i, p in enumerate(out)}
    for p in new or []:
        p = {**p, "phone": normalize_phone(p.get("phone"))} if p.get("phone") else p
        key = person_key(p["name"])
        if key not in index:
            index[key] = len(out)
            out.append(dict(p))
            continue
        cur = out[index[key]]
        for k, v in p.items():
            if k in MERGE_LIST_FIELDS:
                cur[k] = list(dict.fromkeys((cur.get(k) or []) + (v or [])))
            elif v not in (None, "", []) and cur.get(k) in (None, "", []):
                cur[k] = v
    return out
