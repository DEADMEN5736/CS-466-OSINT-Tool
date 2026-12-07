"""Deterministic post-processing that checks and enriches LLM output.

* Hallucination guard: any email / phone the LLM reports must literally appear in the
  source page, otherwise it is dropped.
* Email-format inference: from verified (name, email) pairs, find the pattern the
  organization uses (e.g. first initial + last name) - a classic recon finding.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

EMAIL_FIND_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def digits(s: str | None) -> str:
    return re.sub(r"\D", "", s or "")


def emails_in(text: str) -> set[str]:
    return {e.lower().rstrip(".") for e in EMAIL_FIND_RE.findall(text)}


def verify_contact(email: str | None, phone: str | None, page_text: str) -> tuple[str | None, str | None]:
    """Return (email, phone) with anything not present in page_text removed."""
    lowered = page_text.lower()
    if email and email.lower() not in lowered:
        email = None
    if phone:
        d = digits(phone)
        page_digits = digits(page_text)
        # compare on the last 10 digits so "+1 (309) 677-2587" matches "tel:3096772587"
        if len(d) < 7 or d[-10:] not in page_digits:
            phone = None
    return email, phone


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def _name_parts(full_name: str) -> tuple[str, str] | None:
    # drop titles / suffixes / middle initials
    tokens = [t for t in re.split(r"[\s,]+", _ascii(full_name))
              if t and t.strip(".") not in {"dr", "mr", "mrs", "ms", "prof", "jr", "sr", "ii", "iii", "phd", "md"}]
    tokens = [re.sub(r"[^a-z\-']", "", t) for t in tokens]
    tokens = [t for t in tokens if len(t) > 1]
    if len(tokens) < 2:
        return None
    return tokens[0], tokens[-1].replace("'", "")


PATTERNS = {
    "first.last": lambda f, l: f"{f}.{l}",
    "firstlast": lambda f, l: f"{f}{l}",
    "flast": lambda f, l: f"{f[0]}{l}",
    "f.last": lambda f, l: f"{f[0]}.{l}",
    "first_last": lambda f, l: f"{f}_{l}",
    "firstl": lambda f, l: f"{f}{l[0]}",
    "first": lambda f, l: f,
    "last": lambda f, l: l,
    "lastf": lambda f, l: f"{l}{f[0]}",
    "last.first": lambda f, l: f"{l}.{f}",
}

PATTERN_DESCRIPTIONS = {
    "first.last": "first.last@domain (e.g. jane.doe@)",
    "firstlast": "firstlast@domain (e.g. janedoe@)",
    "flast": "first initial + last name (e.g. jdoe@)",
    "f.last": "first initial . last name (e.g. j.doe@)",
    "first_last": "first_last@domain (e.g. jane_doe@)",
    "firstl": "first name + last initial (e.g. janed@)",
    "first": "first name only (e.g. jane@)",
    "last": "last name only (e.g. doe@)",
    "lastf": "last name + first initial (e.g. doej@)",
    "last.first": "last.first@domain (e.g. doe.jane@)",
}


def infer_email_format(pairs: list[tuple[str, str]]) -> dict:
    """pairs: [(full_name, email)]. Returns pattern stats.

    Also recognizes patterns with an extra middle initial (e.g. 'akbacon' for Amy Bacon
    is first-initial + middle-initial + last) as 'flast (with middle initial)'.
    """
    counts: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    tested = 0
    for name, email in pairs:
        parts = _name_parts(name)
        if not parts or "@" not in email:
            continue
        local, domain = email.lower().split("@", 1)
        local = local.replace("-", "")
        first, last = parts[0].replace("-", ""), parts[1].replace("-", "")
        tested += 1
        domains[domain] += 1
        matched = next((p for p, fn in PATTERNS.items() if fn(first, last) == local), None)
        if not matched and len(local) == len(last) + 2 and local[0] == first[0] and local.endswith(last):
            matched = "fmlast"
        counts[matched or "unknown"] += 1

    known = {k: v for k, v in counts.items() if k != "unknown"}
    best = max(known, key=known.get) if known else None
    descr = PATTERN_DESCRIPTIONS.get(best, "first initial + middle initial + last name (e.g. jqdoe@)" if best == "fmlast" else None)
    return {
        "pattern": best,
        "description": descr,
        "matches": known.get(best, 0) if best else 0,
        "tested": tested,
        "confidence": round(known.get(best, 0) / tested, 2) if best and tested else 0.0,
        "domain": domains.most_common(1)[0][0] if domains else None,
        "breakdown": dict(counts),
    }
