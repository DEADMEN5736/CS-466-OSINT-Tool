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

Measured on eval/bradley_extraction.json (no LLM calls): precision 0.97, recall 0.99, F1 0.98,
email accuracy 0.98 with 1 wrong email. Tuned on those same pages, so expect less on other layouts. The pipeline's hallucination guard
and attribution check still run on the result.
"""

from __future__ import annotations

import re
import unicodedata

from bs4 import BeautifulSoup

from .analysis import _NAME_HEADING, _NOT_NAME, email_name_score, is_fax, person_key
from .media import _name_tokens

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}\b")
AFFILIATE_SECTION = re.compile(r"\b(advis\w*|board|council|trustee\w*|emerit\w*|alumni association|partners?|"
                               r"donors?)\b", re.I)
HEADS = ["h2", "h3", "h4", "h5", "h6", "strong", "b"]
SECTION = {"h1", "h2", "h3", "h4"}
LOCATION = re.compile(r"\b(hall|room|building|bldg|suite|floor|library)\b.*\d|"
                      r"\b(center|centre|complex|annex|pavilion|house)\s+\d+[A-Z]?$|"  # "... Convergence Center 4278"
                      r"^[A-Z][a-z]+(?: [A-Z][a-z]+)*, [A-Z]{2}$", re.I)
CARD_CHARS = 400
# Words that make a capitalized two-word string a job title, not a name ("Java Developer",
# "Network Engineer II"). Common surnames (Head, Lead, Chancellor...) are deliberately left out.
ROLE_WORDS = {"developer", "engineer", "specialist", "administrator", "analyst", "coordinator", "manager",
              "director", "assistant", "associate", "professor", "lecturer", "instructor", "technician",
              "officer", "consultant", "librarian", "counselor", "advisor", "adviser", "architect",
              "programmer", "designer", "supervisor", "secretary", "representative", "generalist",
              "recruiter", "accountant", "controller", "treasurer", "registrar", "chair", "dean",
              "provost", "president", "fellow", "scientist", "nurse", "therapist", "trainer", "coach",
              "editor", "writer", "producer", "strategist", "auditor", "investigator", "liaison",
              "receptionist", "clerk", "operator", "webmaster", "integration", "database", "network",
              "systems", "software", "infrastructure", "helpdesk"}


def has_role_word(text: str) -> bool:
    return bool({w.lower() for w in re.split(r"[^A-Za-z]+", text) if w} & ROLE_WORDS)


def _strip_chrome(soup):
    """Drop scripts and the site's navigation, header and footer, but keep the <header>/<footer> inside
    each card (<article>): WordPress post grids put the person's name in the card's own header."""
    for t in soup(["script", "style", "nav", "noscript"]):
        t.decompose()
    for t in soup(["header", "footer"]):
        if not t.find_parent("article"):
            t.decompose()
    return soup


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def is_name(text: str) -> bool:
    if len(text) > 60 or not _NAME_HEADING.fullmatch(_ascii(text)):  # "Juan Ríos Vega" is a name too
        return False
    words = {w.strip(".,").lower() for w in text.split()}
    return not (words & _NOT_NAME or has_role_word(text))


UI_WORDS = {"tour", "request", "info", "give", "donate", "register", "login", "log", "in", "search", "share",
            "email", "call", "view", "profile", "bio", "back", "top", "next", "previous", "close", "submit",
            "website", "download", "cv", "vita", "schedule", "appointment", "now", "here", "click", "see", "all"}


def _ui_text(text: str) -> bool:
    """Button and menu labels ("Apply", "Read More", "Visit/TOUR") that sit inside cards."""
    words = [w.lower() for w in re.split(r"[^A-Za-z]+", text) if w]
    return bool(words) and all(w in _NOT_NAME or w in UI_WORDS for w in words)


def _title_like(text: str) -> bool:
    return (3 < len(text) < 120 and text[0].isupper() and not EMAIL.search(text) and not PHONE.search(text)
            and not is_name(text) and not LOCATION.search(text) and not _ui_text(text))


def _email_matches(name: str, email: str) -> bool:
    return email_name_score(email, name) >= 1  # whole-name formats only: 'Ben' is not in benefits@


def people_from_cards(html: str) -> list[dict]:
    """[{name, title, email, phone, department, location, affiliation}] read from the page's cards."""
    if not html:
        return []
    soup = _strip_chrome(BeautifulSoup(html, "html.parser"))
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
        inside = {id(d) for d in tag.descendants}  # <h4><strong>Name</strong></h4> is one name, not two
        for el in tag.next_elements:
            if id(el) in inside:
                continue
            el_name = getattr(el, "name", None)
            if el_name in HEADS and id(el) in name_tags:
                closed = True  # the card ends where the next person starts
                break
            if el_name in SECTION and el is not tag:
                break  # a new section ("Contact us", "Council of Advisors") ends the card
            if isinstance(el, str):
                # "<strong>Kenneth Adams</strong>, Chief Strategy Officer, Foxhole" -> drop the joiner
                txt = _clean(el).lstrip(",;:|-\u2013\u2014 ")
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
        phone = next((m.group(0) for m in PHONE.finditer(card) if not is_fax(card, m.start(), m.end())), None)
        title = next((p for p in parts if _title_like(p)), None)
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


def profile_title(html: str, name: str) -> str | None:
    """The job title on a person's own profile page: the role line right after their name.

    Profile pages ("Austin Bennett / Java Developer / Morgan Hall 400") rarely label the title, so only a
    line within the next few text fragments that contains a role word (Developer, Professor, Director...)
    is accepted; a building, phone, email, button label or another name is skipped."""
    if not html or not name:
        return None
    soup = _strip_chrome(BeautifulSoup(html, "html.parser"))
    key = person_key(name)
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "strong", "span", "div"]):
        if tag.find(["h1", "h2", "h3", "h4", "p", "div"]) or person_key(_clean(tag.get_text(" ", strip=True))) != key:
            continue
        seen = 0
        for el in tag.next_elements:
            if not isinstance(el, str) or el.parent is tag:
                continue
            txt = _clean(el)
            if not txt or person_key(txt) == key or getattr(el.parent, "name", None) in ("style", "script"):
                continue
            seen += 1
            if _title_like(txt) and has_role_word(txt):
                return txt[:120]
            if seen >= 6:
                break
    return None


LABEL_CHARS = 60
ROLE_HINT = re.compile(r"^(help|service|support|info|office|admin|contact|hr|it|tech|desk|dean|president|"
                       r"provost|center|centre|dept|department|team|staff|security|police|payroll|benefits|"
                       r"finance|records|registrar|admissions|alumni|media|news|web|library|events|housing|"
                       r"parking|career|giving|grants|research|billing|bursar|cashier|wellness|tickets|dining|"
                       r"privacy|legal|titleix|abuse|safety|transfer|enroll|orientation|webmaster|postmaster|"
                       r"marketing|facilities|compliance|accessibility|disability|counsel|athletics|bookstore|"
                       r"international|financialaid|finaid|transcripts|graduate|undergrad)", re.I)


def _looks_personal(label: str, local: str) -> bool:
    """A label that is a person's name matching the address (accents and all): 'Juan Ríos Vega' for
    jriosvega@. An office name is not a person's ('Financial Aid' for financialaid@)."""
    words = label.split()
    if not 2 <= len(words) <= 4 or not all(w[:1].isupper() for w in words) or not is_name(label):
        return False
    return email_name_score(local + "@x", label) >= 2


def spelled_label(local: str, text: str) -> str | None:
    """The phrase on the page that a run-together mailbox name spells: 'centerforcybersecurity' ->
    'Center for Cybersecurity', 'campusrec' -> 'Campus Recreation' (prefix of the phrase's last word)."""
    key = re.sub(r"[^a-z]", "", local.lower())
    if len(key) < 6:
        return None
    words = re.findall(r"[A-Za-z][A-Za-z'&-]*", text)
    best = None
    for i in range(len(words)):
        compact = ""
        for j in range(i, min(i + 6, len(words))):
            compact += re.sub(r"[^a-z]", "", words[j].lower())
            if not key.startswith(compact[:len(key)]):
                break
            if compact == key or (compact.startswith(key) and len(compact) - len(key) < len(words[j])):
                phrase = " ".join(words[i:j + 1])
                if compact == key:
                    return phrase
                best = best or phrase
                break
    return best


def role_contacts(html: str, people: list[dict]) -> list[dict]:
    """Shared mailboxes on the page (helpdesk@, president@, centerfor...@) that belong to no listed person,
    labelled by the link text or the nearest heading above them."""
    if not html:
        return []
    soup = _strip_chrome(BeautifulSoup(html, "html.parser"))
    taken = {(p.get("email") or "").lower() for p in people}
    page_text = soup.get_text(" ", strip=True)
    found = []  # (email, node) in page order: visible addresses and mailto: links
    for node in soup.find_all(string=EMAIL):
        found += [(e, node) for e in EMAIL.findall(str(node))]
    for a in soup.find_all("a", href=re.compile(r"^mailto:", re.I)):
        addr = a["href"][7:].split("?")[0].strip()
        if EMAIL.fullmatch(addr):
            found.append((addr, a))
    out, seen = [], set()
    for email, node in found:
        email = email.lower().rstrip(".")
        if email in taken or email in seen:
            continue
        if any(_email_matches(p["name"], email) for p in people):
            continue  # a person's own address that their card did not show
        local = email.split("@")[0]
        if not ROLE_HINT.search(local) and "." not in local and len(local) <= 8:
            continue  # looks like a personal handle (jdoe@), not a role mailbox
        seen.add(email)
        link = node if getattr(node, "name", None) == "a" else node.find_parent("a")
        link_text = _clean(link.get_text(" ", strip=True)) if link else ""
        head = node.find_previous(["h1", "h2", "h3", "h4", "strong", "b"])
        head_text = _clean(head.get_text(" ", strip=True)) if head else ""
        # a label is a short name for the mailbox, not a sentence ("The Office of the President leads...")
        # (a link's own text may look like a name - "Campus Recreation" - and still be the mailbox's label)
        label = next((t for t, from_heading in ((link_text, False), (head_text, True))
                      if t and len(t) <= LABEL_CHARS and not EMAIL.fullmatch(t)
                      and not (from_heading and is_name(t))), "")
        if label and _looks_personal(label, local):
            continue  # 'Juan Ríos Vega' -> jriosvega@: a person, not a role mailbox
        if not label:
            label = spelled_label(local, page_text) or local.replace(".", " ").title()
        out.append({"label": label[:80], "email": email, "phone": None})
    return out


def fill_from_cards(people: list[dict], html: str, missing: list[str]) -> tuple[list[dict], int]:
    """Recall without an LLM call: add the page's card people whose names the LLM skipped.

    Returns (added people as dicts, how many of `missing` the cards covered). The caller decides whether
    that is enough or a second LLM pass is still needed.
    """
    want = {person_key(n) for n in missing}
    known = {person_key(p["name"]) for p in people}
    added = [c for c in people_from_cards(html) if person_key(c["name"]) in want and person_key(c["name"]) not in known]
    return added, len(added)


def profile_person(html: str, text: str | None = None, scope: str | None = None) -> dict | None:
    """The one person a profile page is about: the page's main heading (<h1>) is their name.

    Directory pages put names in h2-h6 / bold card headings, which people_from_cards reads; it skips
    <h1> because that is usually the page title ("Staff Directory"). On a profile page (/staff/jdoe)
    the <h1> is the person, so no-LLM runs found nobody on such pages. Their title is the role line
    after the name, and the email and phone are read like profile enrichment does (an address built
    from their name on an in-scope domain; the nearest phone that is not a fax)."""
    if not html:
        return None
    soup = _strip_chrome(BeautifulSoup(html, "html.parser"))
    names = [t for t in (_clean(h.get_text(" ", strip=True)) for h in soup.find_all("h1")) if is_name(t)]
    if len(set(names)) != 1:
        return None
    name = names[0]
    from .enrich import extract_profile_contacts

    email, phone = (None, None)
    if scope:
        email, phone = extract_profile_contacts(text or soup.get_text(" ", strip=True), name, scope)
    return {"name": name, "title": profile_title(html, name), "email": email, "phone": phone}


PROFILE_PATH = re.compile(r"/(?:staff|faculty|people|person|persons|directory|profiles?|bios?|team|employees?|"
                          r"experts?|members?)(?:/|[-_.?=]|$)", re.I)


def people_from_links(html: str) -> list[dict]:
    """People a directory page lists only as links to their profiles: <li><a href="/staff/jdoe">Jane Doe</a>.

    Such pages carry no titles or contacts, so the card reader finds nobody; the graph then attaches each
    link as the person's profile URL and profile enrichment reads the rest from their own page. To stay
    precise without an LLM, a list counts only with at least 3 name links in one container, each pointing
    to a people-like path (/staff/, /faculty/, /people/, /directory/, /profile...)."""
    if not html:
        return []
    from urllib.parse import urlparse

    soup = _strip_chrome(BeautifulSoup(html, "html.parser"))
    groups: dict[int, list] = {}
    for a in soup.find_all("a", href=True):
        text = _clean(a.get_text(" ", strip=True))
        if not is_name(text) or not PROFILE_PATH.search(urlparse(a["href"]).path or ""):
            continue
        box = a.find_parent(["ul", "ol", "table", "section", "div"])
        groups.setdefault(id(box), []).append((text, a))
    out, seen = [], set()
    for items in groups.values():
        if len(items) < 3:
            continue
        for name, a in items:
            key = person_key(name)
            if key in seen:
                continue
            seen.add(key)
            head = a.find_previous(["h1", "h2", "h3"])
            section = _clean(head.get_text(" ", strip=True))[:80] if head else None
            out.append({"name": name, "title": None, "email": None, "phone": None, "department": section or None,
                        "location": None,
                        "affiliation": "affiliate" if section and AFFILIATE_SECTION.search(section) else "employee"})
    return out


def page_extraction(html: str, scope: str | None = None, text: str | None = None):
    """The cards as a PageExtraction, the same shape the LLM returns (None when the page has no cards).

    A page without cards whose main heading is a person's name is read as that person's profile; a page that
    lists people only as links to their profiles yields their names (people_from_links)."""
    from .models import Employee, PageExtraction, RoleContact

    cards = people_from_cards(html)
    people = []
    for p in cards:
        try:
            people.append(Employee(**p))
        except ValueError:  # e.g. a malformed email: keep the person without it
            people.append(Employee(**{**p, "email": None, "phone": None}))
    roles = []
    for r in role_contacts(html, cards):
        try:
            roles.append(RoleContact(**r))
        except ValueError:
            pass
    if not people and not roles:
        if person := profile_person(html, text, scope):
            people.append(Employee(**person))
        else:  # a directory of name links: names now, details from their profile pages (enrichment)
            people += [Employee(**p) for p in people_from_links(html)]
    return PageExtraction(employees=people, role_contacts=roles) if people or roles else None


# ----------------------------------------------------------------------------- documents

DOC_TYPES = [  # first match wins; checked against the title and the opening text
    ("IT/security policy", r"acceptable use|information security|it polic|data (?:classification|security|"
                           r"governance)|password|computing|network use|technology polic"),
    ("faculty handbook", r"faculty handbook"),
    ("student handbook", r"student handbook|code of (?:student )?conduct"),
    ("employee handbook", r"employee handbook|staff handbook|personnel (?:handbook|manual)"),
    ("org chart", r"organi[sz]ational chart|org chart"),
    ("policy", r"\bpolic(?:y|ies)\b|procedure|guideline"),
]
# Facts an attacker would note, strongest signals first (used to pick sentences and rate sensitivity).
HIGH_SIGNALS = re.compile(r"\b(password|passphrase|reset|mfa|multi-?factor|two-?factor|duo|vpn|remote access|"
                          r"help ?desk|service desk|badges?|key ?cards?|access cards?|wire transfers?|direct deposit|"
                          r"bank accounts?|payroll|credentials?|usernames?|passwords)\b", re.I)
MEDIUM_SIGNALS = re.compile(r"\b(approv\w*|authori[sz]\w*|report(?:s|ing)? to|contact|extension|vendor|software|"
                            r"system|email|phone|confidential|sensitive|records|incident)\b", re.I)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", _clean(text))
    return [p for p in parts if 40 <= len(p) <= 300 and not re.search(r"\.{4,}|…{2,}", p)]


def html_title(html: str) -> str:
    """A web page's own name: its main <h1>, else its <title> without the ' | Site name' suffix."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main") or soup
    h1 = main.find("h1")
    text = _clean(h1.get_text(" ", strip=True)) if h1 else ""
    if not 4 <= len(text) <= 150 and soup.title:
        text = re.split(r"\s+[|\u2013\u2014-]\s+", _clean(soup.title.get_text()))[0]
    return text if 4 <= len(text) <= 150 else ""


def document_analysis(text: str, url: str, metadata: dict | None = None, html: str = ""):
    """A DocumentAnalysis built without an LLM: type from keywords, title from metadata or the first
    line, the sentences with the most security signals as facts, sensitivity from how strong they are.
    Clearly labelled in the summary so nobody mistakes it for a model's reading."""
    from .models import DocumentAnalysis

    meta_title = _clean((metadata or {}).get("title") or "")
    first_line = next((ln.strip() for ln in (text or "").splitlines() if 8 <= len(ln.strip()) <= 120), "")
    title = meta_title or html_title(html) or first_line or url.rstrip("/").rsplit("/", 1)[-1]
    head = f"{title} {url} {(text or '')[:3000]}".lower()
    doc_type = next((t for t, pattern in DOC_TYPES if re.search(pattern, head)), "other")
    scored = []
    for i, sent in enumerate(_sentences(text or "")):
        score = 3 * len(HIGH_SIGNALS.findall(sent)) + len(MEDIUM_SIGNALS.findall(sent))
        if score >= 2:
            scored.append((score, i, sent))
    top = [sent for _, _, sent in sorted(sorted(scored, reverse=True)[:6], key=lambda x: x[1])]
    high = sum(1 for _, _, sent in scored if HIGH_SIGNALS.search(sent))
    sensitivity = "high" if high >= 3 else "medium" if scored else "low"
    summary = (f"Automatic keyword reading (no LLM was available): classified as {doc_type} from its title and "
               f"opening text; {len(scored)} passages mention security-relevant processes"
               + (f", {high} of them passwords, access, help desk or payments." if high else "."))
    return DocumentAnalysis(title=title[:200], doc_type=doc_type, summary=summary,
                            security_relevant_items=top, sensitivity=sensitivity)
