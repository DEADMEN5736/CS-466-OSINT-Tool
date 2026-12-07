"""No-LLM fallback extraction: people from a page's own card structure.

Staff directories put each person's name in a heading or bold label, followed by their title, email
and phone. When every LLM is unavailable (free-tier quotas run out mid-run), this reads those cards
deterministically so a page's people are not lost:

  * a person = a heading/bold text that looks like a name (the same test the recall check uses);
  * their card = the text after it, up to the next person's name, a new section heading, or 400 chars;
  * title = the first plain line of the card (not an email, phone, room or "City, ST");
  * email = an address in the card that matches the name, else the card's only address when the
    card is bounded by the next person (so a page's shared "Contact us" address is not attached
    to the last person);
  * department = the nearest section heading above; a section such as "Council of Advisors",
    "Board" or "Trustees" makes the people affiliates rather than employees.

Measured on eval/bradley_extraction.json (no LLM calls): precision 0.96, recall 0.84, F1 0.90,
email accuracy 0.98 with 1 wrong email - close to one LLM pass. The pipeline's hallucination guard
and attribution check still run on the result.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

from .analysis import _NAME_HEADING, _NOT_NAME, person_key
from .media import _name_tokens

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}\b")
AFFILIATE_SECTION = re.compile(r"\b(advis\w*|board|council|trustee\w*|emerit\w*|alumni association|partners?|"
                               r"donors?)\b", re.I)
HEADS = ["h2", "h3", "h4", "h5", "h6", "strong", "b"]
SECTION = {"h1", "h2", "h3", "h4"}
LOCATION = re.compile(r"\b(hall|room|building|bldg|suite|floor|library)\b.*\d|"
                      r"^[A-Z][a-z]+(?: [A-Z][a-z]+)*, [A-Z]{2}$", re.I)
CARD_CHARS = 400


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def is_name(text: str) -> bool:
    if len(text) > 60 or not _NAME_HEADING.fullmatch(text):
        return False
    return not ({w.strip(".,").lower() for w in text.split()} & _NOT_NAME)


def _email_matches(name: str, email: str) -> bool:
    first, last = _name_tokens(name) or ("", "")
    local = email.split("@")[0].lower()
    return bool(last) and (last[:4] in local or (len(first) > 2 and first in local))


def people_from_cards(html: str) -> list[dict]:
    """[{name, title, email, phone, department, location, affiliation}] read from the page's cards."""
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        t.decompose()
    tags = [t for t in soup.find_all(HEADS) if is_name(_clean(t.get_text(" ", strip=True)))]
    name_tags = {id(t) for t in tags}
    out, seen = [], set()
    for tag in tags:
        name = _clean(tag.get_text(" ", strip=True))
        key = person_key(name)
        if key in seen:
            continue
        seen.add(key)
        parts, size, closed = [], 0, False
        for el in tag.next_elements:
            el_name = getattr(el, "name", None)
            if el_name in HEADS and id(el) in name_tags:
                closed = True  # the card ends where the next person starts
                break
            if el_name in SECTION and el is not tag:
                break  # a new section ("Contact us", "Council of Advisors") ends the card
            if isinstance(el, str):
                txt = _clean(el)
                if txt and el.parent is not tag and txt != name:
                    parts.append(txt)
                    size += len(txt)
                    if size > CARD_CHARS:
                        break
        card = " | ".join(parts)
        emails = list(dict.fromkeys(EMAIL.findall(card)))
        email = next((e for e in emails if _email_matches(name, e)), None)
        if email is None and closed and len(emails) == 1:
            email = emails[0]
        phone = next(iter(PHONE.findall(card)), None)
        title = next((p for p in parts if 3 < len(p) < 120 and p[0].isupper() and not EMAIL.search(p)
                      and not PHONE.search(p) and not is_name(p) and not LOCATION.search(p)), None)
        location = next((p for p in parts if LOCATION.search(p) and len(p) < 80), None)
        section = None
        for prev in tag.find_all_previous(["h1", "h2", "h3"]):
            txt = _clean(prev.get_text(" ", strip=True))
            if txt and prev.name != tag.name and not is_name(txt):
                section = txt[:80]
                break
        out.append({"name": name, "title": title, "email": email, "phone": phone, "department": section,
                    "location": location,
                    "affiliation": "affiliate" if section and AFFILIATE_SECTION.search(section) else "employee"})
    return out


def page_extraction(html: str):
    """The cards as a PageExtraction, the same shape the LLM returns (None when the page has no cards)."""
    from .models import Employee, PageExtraction

    people = []
    for p in people_from_cards(html):
        try:
            people.append(Employee(**p))
        except ValueError:  # e.g. a malformed email: keep the person without it
            people.append(Employee(**{**p, "email": None, "phone": None}))
    return PageExtraction(employees=people) if people else None
