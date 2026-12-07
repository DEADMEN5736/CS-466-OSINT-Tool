"""Profile-page enrichment: pull a person's email/phone from their own profile page, without an LLM.

Listing pages often show only name + title; the linked profile page carries the contact details.
Extraction is deterministic and conservative (precision over recall):
  * email  - must be on the target's domain and its local part must contain the person's last name
  * phone  - the phone number closest to that email (or to the person's name) on the page
"""

from __future__ import annotations

import re

from .analysis import emails_in, normalize_phone, person_key
from .media import _name_tokens, _norm

PHONE_RE = re.compile(r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}\b")


def _email_score(email: str, tokens: tuple[str, str]) -> int:
    local = email.split("@", 1)[0].lower().replace(".", "").replace("_", "").replace("-", "")
    first, last = tokens
    score = 0
    if last in local:
        score += 2
        if local.startswith(first) or local.startswith(first[0]):
            score += 1
    return score


def extract_profile_contacts(text: str, name: str, scope_domain: str) -> tuple[str | None, str | None]:
    """Return (email, phone) for `name` from a profile page's text, or Nones if not confident."""
    tokens = _name_tokens(name)
    if not tokens:
        return None, None
    lowered = text.lower()
    emails = [e for e in emails_in(text) if e.split("@", 1)[1] == scope_domain or e.endswith("." + scope_domain)]
    scored = sorted(((_email_score(e, tokens), e) for e in emails), reverse=True)
    email = scored[0][1] if scored and scored[0][0] >= 2 else None

    anchor = lowered.find(email) if email else _norm(text).find(tokens[1])
    phone = None
    if anchor >= 0:
        best = None
        for m in PHONE_RE.finditer(text):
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
