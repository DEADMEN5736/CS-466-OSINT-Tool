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

from .tools.dns_recon import hardening_steps

EMAIL_FIND_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def digits(s: str | None) -> str:
    return re.sub(r"\D", "", s or "")


def emails_in(text: str) -> set[str]:
    return {e.lower().rstrip(".") for e in EMAIL_FIND_RE.findall(text)}


_OBFUSCATED_AT = re.compile(r"\s*[\[({<]\s*at\s*[\])}>]\s*", re.I)
_OBFUSCATED_DOT = re.compile(r"\s*[\[({<]\s*dot\s*[\])}>]\s*", re.I)


def deobfuscate(text: str) -> str:
    """'jdoe [at] x [dot] edu' / 'jdoe(at)x.edu' -> 'jdoe@x.edu': the usual anti-scraping spellings."""
    return _OBFUSCATED_DOT.sub(".", _OBFUSCATED_AT.sub("@", text or ""))


_EXTENSION = re.compile(r"(?:ext\.?|x|extension)\s*\d", re.I)


_FAX_BEFORE = re.compile(r"(?:\bfax|\bfacsimile|\bf\s*[:.])\s*(?:number|no\.?|#)?\s*[:.|\-]?\s*"
                         r"(?:\+?1[\s.\-]?)?\(?\s*$", re.I)
_PHONE_AND_FAX = re.compile(r"\b(?:phone|tel|telephone|voice)\s*(?:/|&|and)\s*fax\b", re.I)
# after the number, on the same line: "(fax)", or a bare "fax" that is not the next number's label ("Fax: ...")
_FAX_AFTER = re.compile(r"^[ \t]*[\[(][ \t]*(?:fax|facsimile)[ \t]*[\])]|"
                        r"^[ \t,;\-]*(?:fax|facsimile)\b(?![ \t]*(?:[:#|]|number\b|no\b|\(?\+?\d))", re.I)


def is_fax(text: str, start: int, end: int) -> bool:
    """True when the number at text[start:end] is labelled as a fax ('Fax: (309) 677-2222', 'F: ...',
    '(309) 677-2222 (fax)'). A 'Phone/Fax:' number is a phone too."""
    before = text[max(0, start - 24):start]
    if _FAX_BEFORE.search(before) and not _PHONE_AND_FAX.search(before):
        return True
    return bool(_FAX_AFTER.match(text[end:end + 12]))


def number_on_page(number: str, text: str) -> bool:
    """True when the phone number's digits appear in `text` as one number, and not only as a fax.

    Compared on the last 10 digits (so "+1 (309) 677-2587" matches "tel:3096772587"), with only
    separators between the digits and no other digit right before or after them (a lone leading country
    code '1' is fine). Extensions are not compared. A number the page only lists as a fax is not a phone
    (a fax was reported as people's phone when it sat next to their email)."""
    d = digits(_EXTENSION.split(number, 1)[0])[-10:]
    if len(d) < 7:
        return False
    pattern = r"(?:(?<!\d)|(?<=(?<!\d)1))" + r"\W{0,3}".join(d) + r"(?!\d)"
    return any(not is_fax(text, m.start(), m.end()) for m in re.finditer(pattern, text or ""))


def verify_contact(email: str | None, phone: str | None, page_text: str) -> tuple[str | None, str | None]:
    """Return (email, phone) with anything not present in page_text removed.

    An email must be one of the page's addresses exactly (a substring test let an invented 'jdoe@' pass
    because the page listed 'ajdoe@'); obfuscated spellings like 'jdoe [at] x.edu' count. Each phone
    number must appear on the page as a number of its own: matching against all of the page's digits
    glued together let a made-up number "appear" across a ZIP code and the next phone number. Several
    numbers in one value are checked one by one."""
    if email and email.lower() not in emails_in(deobfuscate(page_text)):
        email = None
    if phone:
        kept = [n.strip() for n in _PHONE_SPLIT.split(phone) if n.strip() and number_on_page(n, page_text)]
        phone = ", ".join(kept) or None
    return email, phone


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


# ----------------------------------------------------------------------------- extraction recall check
_NAME_HEADING = re.compile(r"(?:Dr\. |Prof\. )?[A-Z][a-zA-Z'\-]+(?: [A-Z]\.?| [A-Z][a-zA-Z'\-]+){1,3}(?:,? (?:Jr|Sr|II|III|IV|PhD)\.?)?")
_NOT_NAME = {"team", "leadership", "board", "chair", "vice", "office", "staff", "center", "university", "department",
             "college", "advisory", "council", "contact", "us", "our", "about", "news", "events", "faculty",
             "administration", "directors", "trustees", "members", "committee", "services", "program", "programs",
             "resources", "information", "technology", "human", "president", "provost", "dean", "emeritus", "life",
             "students", "student", "alumni", "giving", "more", "read", "learn", "apply", "visit", "home", "menu",
             "senior", "executive", "academic", "affairs", "support", "development", "research", "school", "the",
             "and", "of", "for", "meet", "welcome", "connect", "follow", "quick", "links", "related", "resources",
             "cybersecurity", "security", "engineering", "business", "health", "arts", "sciences", "science",
             "plan", "plans", "statement", "vision", "mission", "values", "strategy", "strategic", "updates",
             "update", "documents", "document", "scorecard", "balanced", "innovations", "innovation", "initiatives",
             "priorities", "report", "reports", "policy", "policies", "overview", "history", "goals", "awards",
             "award", "highlights", "opportunities", "partners", "supporting", "frequently", "asked", "questions",
             "hours", "location", "locations", "directions", "calendar", "forms", "form", "guidelines", "boundary",
             # office names that read like "First Last" ("Financial Aid", "Campus Recreation")
             "financial", "aid", "library", "libraries", "housing", "parking", "dining", "athletics", "admission",
             "admissions", "registrar", "career", "careers", "accounts", "billing", "bursar", "payroll", "benefits",
             "facilities", "marketing", "communications", "counseling", "wellness", "recreation", "campus",
             "international", "global", "graduate", "undergraduate", "records", "safety", "public", "relations",
             "media", "help", "desk", "helpdesk", "operations", "general", "inquiries"}


def name_headings(html: str) -> list[str]:
    """Distinct person-like names used as headings/bold labels (directory cards put names there).

    A cheap, deterministic estimate of how many people a page lists, used to catch an LLM
    extraction that silently drops most of them.
    """
    from bs4 import BeautifulSoup

    if not html:
        return []
    out = {}
    for tag in BeautifulSoup(html, "html.parser").find_all(["h2", "h3", "h4", "h5", "h6", "strong", "b"]):
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if len(text) > 60 or not _NAME_HEADING.fullmatch(text):
            continue
        words = {w.strip(".,").lower() for w in text.split()}
        if words & _NOT_NAME:
            continue
        out.setdefault(person_key(text), text)
    return list(out.values())


def missed_names(expected: list[str], extracted: list[str]) -> list[str]:
    got = {person_key(n) for n in extracted}
    return [n for n in expected if person_key(n) not in got]


# ----------------------------------------------------------------------------- high-value targets
# Roles a social engineer would prioritise, checked in this order (first match wins).
TARGET_CATEGORIES = [
    ("Executive support", r"executive assistant|assistant to the|chief of staff|office manager"),
    ("Executive", r"(?<!council )(?<!senate )(?<!association )\bpresident\b|\bprovost\b|chancellor|\bchief\b|\bc[efio]o\b|general counsel|executive director"
                  r"|\bdean\b|\btrustee"),
    ("IT / privileged access", r"\bit\b|information technology|technology services|\bsystems? (?:admin|engineer|analyst)"
                               r"|network|cyber ?security|information security|help ?desk|service desk|technical support"
                               r"|\bsupport specialist|database|infrastructure|developer|web services|\bciso\b|programmer"
                               r"|systems integration|data integration|endpoint|enterprise (?:solutions|applications|systems)"
                               r"|systems development|computer facilities|devops|cloud|identity|active directory"),
    ("Finance / payments", r"financ|accounting|accountant|accounts payable|payroll|controller|comptroller|treasur"
                           r"|bursar|procurement|purchasing|budget|business office|student accounts"),
    ("HR / personnel data", r"human resources|\bhr\b|recruit|benefits|talent|personnel|employee relations"),
]
_ACADEMIC = re.compile(r"\b(professor|lecturer|instructor|faculty)\b")
_ADMIN_WORDS = re.compile(r"\b(dean|chair|director|president|provost|chief|vice)\b")


# A title that makes someone a student (or alumnus). Student-*serving* staff titles such as
# "Director of Student Affairs" or "Student Success Coordinator" must not match.
_STUDENT_ROLE = re.compile(
    r"\b(student (worker|employee|assistant|ambassador|athlete|intern|representative|leader|senator|"
    r"body president|government|manager|supervisor)s?"
    r"|(undergraduate|graduate|doctoral|ph\.? ?d\.?|master'?s|mba) (student|candidate)s?"
    r"|graduate (research |teaching )?assistants?|\b(ga|gta|gra)\b"
    r"|alumn(a|us|i|ae)\b(?! (relations|affairs|engagement|office|association|programs?|services|giving))"
    r"|class of (19|20)\d\d|\b(freshman|sophomore|junior|senior) (majoring|student)"
    r"|\bmajor(ing)? in\b)", re.I)
_STUDENT_ONLY = re.compile(r"^\s*(student|students|undergraduate|graduate student|intern)\s*[,.]?\s*$", re.I)
_STAFF_ROLE = re.compile(
    r"\b(director|coordinator|manager(?! of student)|dean|professor|lecturer|instructor|advis[oe]r|counsel(l)?or|"
    r"officer|specialist|administrator|chair|vice president|provost|librarian|registrar|secretary|"
    r"analyst|engineer|technician|accountant)\b", re.I)


def is_student(title: str | None, department: str | None = None) -> bool:
    """True when a person's title says they are a student, student worker or alumnus.

    Staff words win (a 'Graduate Student Services Coordinator' is staff) unless the title is
    explicitly a student job ('Student Worker', 'Graduate Assistant')."""
    t = (title or "").strip()
    if not t:
        return False
    if _STUDENT_ONLY.match(t):
        return True
    if not _STUDENT_ROLE.search(t):
        return False
    explicit = re.search(r"\b(student (worker|employee|assistant|ambassador|athlete|intern|representative)|"
                         r"graduate (research |teaching )?assistant|class of)", t, re.I)
    return bool(explicit) or not _STAFF_ROLE.search(t)


def target_category(title: str | None, department: str | None) -> str | None:
    """High-value social-engineering category for a role, or None.

    Teaching faculty are excluded unless they also hold an administrative post: a 'Professor of
    Finance' has no access to the payment system, a 'Professor and Dean' is an executive."""
    t = f"{title or ''} | {department or ''}".lower()
    if not t.strip(" |"):
        return None
    categories = TARGET_CATEGORIES
    if _ACADEMIC.search(t):  # faculty: only an administrative post (dean, provost...) makes them a target
        if not _ADMIN_WORDS.search(t):
            return None
        categories = [c for c in TARGET_CATEGORIES if c[0] == "Executive"]
    for name, pattern in categories:
        if re.search(pattern, t):
            return name
    return None


def high_value_targets(people: list[dict]) -> dict[str, list[dict]]:
    """{category: [person, ...]} for employees only (trustees/external people are reported separately)."""
    out: dict[str, list[dict]] = {}
    for p in people:
        if p.get("affiliation", "employee") != "employee":
            continue
        cat = target_category(p.get("title"), p.get("department"))
        if cat:
            out.setdefault(cat, []).append(p)
    return out


EXPOSURE_WEIGHTS = {
    "email": 25,           # verified address on a public page: phishing-ready
    "email_inferred": 10,  # guessable from the format: still reachable, less certain
    "phone": 20,           # direct line: vishing / pretext calls
    "photo": 10,           # face for impersonation and physical pretexts
    "social": 10,          # extra channel and personal context
    "role": 25,            # high-value role (IT, finance, HR, executive...)
    "manages": 10,         # others report to them (org chart): approvals carry weight
}


def exposure_score(person: dict, manages: int = 0) -> tuple[int, str, list[str]]:
    """(0-100 score, High/Medium/Low, reasons) for how attractive and reachable a person is.

    Deterministic and explainable: each signal adds a fixed weight, listed in `reasons`.
    """
    parts: list[tuple[str, int]] = []
    if person.get("email"):
        parts.append(("verified email", EXPOSURE_WEIGHTS["email"]))
    elif person.get("email_inferred"):
        parts.append(("guessable email", EXPOSURE_WEIGHTS["email_inferred"]))
    if person.get("phone"):
        parts.append(("direct phone", EXPOSURE_WEIGHTS["phone"]))
    if person.get("photo_url"):
        parts.append(("photo", EXPOSURE_WEIGHTS["photo"]))
    if person.get("social_links"):
        parts.append(("social profile", EXPOSURE_WEIGHTS["social"]))
    if person.get("affiliation", "employee") == "employee" and (
            cat := target_category(person.get("title"), person.get("department"))):
        parts.append((f"high-value role ({cat})", EXPOSURE_WEIGHTS["role"]))
    if manages:
        parts.append((f"manages {manages}", EXPOSURE_WEIGHTS["manages"]))
    score = min(100, sum(w for _, w in parts))
    level = "High" if score >= 60 else "Medium" if score >= 35 else "Low"
    return score, level, [r for r, _ in parts]


def _positions(pattern: str, text: str) -> list[int]:
    return [m.start() for m in re.finditer(pattern, text)]


def _phone_pattern(phone: str) -> str | None:
    d = digits(phone)[-10:]
    return r"(?<!\d)" + r"\D{0,3}".join(d) + r"(?!\d)" if len(d) >= 7 else None


def _owner(pos: int, name_pos: dict[str, list[int]]) -> str | None:
    """The person a contact at `pos` belongs to: nearest name before it, else nearest name after it."""
    before = [(pos - p, n) for n, ps in name_pos.items() for p in ps if p <= pos]
    if before:
        return min(before)[1]
    after = [(p - pos, n) for n, ps in name_pos.items() for p in ps if p > pos]
    return min(after)[1] if after else None


def _locate_names(names: list[str], text: str) -> dict[str, list[int]]:
    """Positions of each person's surname in `text`.

    An occurrence preceded (within 60 chars) by the person's first name is a *full* match and
    belongs to that person alone, so 'Kim Lake' cannot claim 'Kirstin Hillenburg Lake'.
    """
    full: dict[str, list[int]] = {}
    surname_only: dict[str, list[int]] = {}
    for n in names:
        parts = _name_parts(n)
        if not parts:
            continue
        hits = _positions(r"\b" + re.escape(parts[1]) + r"\b", text)
        first = re.compile(r"\b" + re.escape(parts[0]) + r"\b")
        f = [p for p in hits if first.search(text, max(0, p - 60), p)]
        (full if f else surname_only)[n] = f or hits
    claimed = {p for ps in full.values() for p in ps}
    return {**full, **{n: [p for p in ps if p not in claimed] for n, ps in surname_only.items()}}


def email_name_score(email: str, name: str) -> int:
    """How plainly an email address is built from a person's name.

    3 - a usual format: jdoe, j.doe, jane.doe, janedoe, doej, doe.jane, doe, also with a middle initial
        (akbacon, john.q.doe) or a trailing number (jdoe2), or as one part of the address (jdoe.hr,
        bob.smith);
    2 - the surname comes after the first initial or name plus middle names or particles, whole or as
        initials (jriosvega, mgarcialopez, lvanbeethoven), is cut short (cwashing for Washington), or is
        a long surname (7+ letters) found anywhere in the address;
    1 - first-name formats only (jane, janed, jane.admin);
    0 - no visible link.

    Short names never match by substring: Li is not in library@, Ben not in benefits@, Ward not in
    awards@, Park not in parking@ (substring tests did match them, which dropped those shared mailboxes
    as "a staff member's own address" and kept neighbours' addresses on the wrong person)."""
    parts = _name_parts(name)
    local = re.sub(r"\d+$", "", (email or "").split("@", 1)[0].lower())
    toks = [re.sub(r"\d+$", "", t) for t in re.split(r"[._+\-]+", local) if t]
    toks = [t for t in toks if t]
    compact = "".join(toks)
    if not parts or not compact:
        return 0
    first_parts = [x for x in re.split(r"[-']", parts[0]) if x]
    last_parts = [x for x in re.split(r"[-']", parts[1]) if x]
    if not first_parts or not last_parts:
        return 0
    firsts = list(dict.fromkeys(["".join(first_parts)] + [x for x in first_parts if len(x) > 1]))
    lasts = list(dict.fromkeys(["".join(last_parts)] + [x for x in last_parts if len(x) > 1]))
    fi = firsts[0][0]
    pieces = [compact] + (toks if len(toks) > 1 else [])

    def strong(piece: str) -> bool:
        for last in lasts:
            le = re.escape(last)
            if piece in {fi + last, last, last + fi} | {f + last for f in firsts} | {last + f for f in firsts}:
                return True
            if re.fullmatch(f"{fi}[a-z]{le}|{le}{fi}[a-z]", piece) or any(
                    re.fullmatch(f"{re.escape(f)}[a-z]{le}", piece) for f in firsts):
                return True
        return False

    if any(strong(x) for x in pieces):
        return 3
    middles = [re.sub(r"[-']", "", w) for w in _name_words(name)[1:-1]][:3]
    fills = {""}
    for m in middles:  # each middle word whole, as its initial, or left out
        fills = {f + x for f in fills for x in ("", m[0], m)}
    for last in lasts:
        heads = {fi} | set(firsts)
        if any(compact == h + f + last for h in heads for f in fills) or compact in {m + last for m in middles}:
            return 2
        if re.fullmatch(f"{fi}[a-z]{{0,4}}{re.escape(last)}", compact):
            return 2
        if len(last) >= 7 and last in compact:
            return 2
        rest = compact[1:] if compact.startswith(fi) else ""
        if len(last) >= 6 and any(5 <= len(r) < len(last) and last.startswith(r) for r in (rest, rest[1:])):
            return 2
    if any(compact in {f, f + lasts[0][0]} or (len(f) >= 3 and f in toks) for f in firsts):
        return 1
    return 0


def email_matches_name(email: str, name: str) -> bool:
    """Any visible link between the address and the person's name (see email_name_score)."""
    return email_name_score(email, name) >= 1


def attribute_contacts(name: str, email: str | None, phone: str | None, page_text: str,
                       page_names: list[str]) -> tuple[str | None, str | None]:
    """Drop an email/phone that the page attributes to a *different* person.

    The LLM sometimes copies a neighbour's phone onto the next card of a directory. Each
    occurrence of the contact is owned by the closest preceding person name (cards and table
    rows put the name first). The contact is kept if any occurrence is owned by `name`, if an
    email visibly matches the person's name, or if the name cannot be located (cannot judge).
    """
    text = _ascii(page_text)
    name_pos = _locate_names(list(dict.fromkeys(page_names + [name])), text)
    if not name_pos.get(name):
        return email, phone

    def owned(pattern: str | None) -> bool:
        hits = _positions(pattern, text) if pattern else []
        return not hits or any(_owner(p, name_pos) == name for p in hits)

    if email and not email_matches_name(email, name) and not owned(re.escape(email.lower())):
        email = None
    if phone and not owned(_phone_pattern(phone)):
        phone = None
    return email, phone


def _name_words(full_name: str) -> list[str]:
    """Lower-case ASCII name words without titles, suffixes or middle initials."""
    tokens = [t for t in re.split(r"[\s,]+", _ascii(full_name))
              if t and t.strip(".") not in {"dr", "mr", "mrs", "ms", "mx", "prof", "jr", "sr", "ii", "iii", "iv",
                                            "phd", "md", "hon", "rev", "esq", "dds", "edd", "cpa"}]
    tokens = [re.sub(r"[^a-z\-']", "", t) for t in tokens]
    return [t for t in tokens if len(t) > 1]


def _name_parts(full_name: str) -> tuple[str, str] | None:
    tokens = _name_words(full_name)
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


def person_key(name: str) -> str:
    """Canonical identity for de-duplication: 'Dr. Michael R. Lane' == 'Michael Lane' == 'michael lane'."""
    parts = _name_parts(name or "")
    return f"{parts[0]} {parts[1]}" if parts else _ascii(name or "").strip()


_PHONE_SPLIT = re.compile(r"\s*(?:,|;|/|\bor\b)\s*")


def normalize_phone(phone: str | None) -> str | None:
    """'1 (309) 677-3096' / '309.677.3096' / 'tel:3096773096' -> '(309) 677-3096'.

    North American numbers are formatted; extensions are kept; other formats are returned trimmed.
    Multiple numbers separated by ',', ';', '/' or 'or' are normalized individually.
    """
    if not phone or not phone.strip():
        return None
    out = []
    for part in _PHONE_SPLIT.split(phone.strip()):
        part = part.strip().removeprefix("tel:")
        if not part:
            continue
        ext = re.search(r"(?:ext\.?|x|extension)\s*(\d{1,6})\s*$", part, re.I)
        main = part[: ext.start()] if ext else part
        d = digits(main)
        if len(d) == 11 and d.startswith("1"):
            d = d[1:]
        if len(d) == 10:
            formatted = f"({d[:3]}) {d[3:6]}-{d[6:]}"
            out.append(formatted + (f" ext. {ext.group(1)}" if ext else ""))
        else:
            out.append(part)
    return ", ".join(dict.fromkeys(out)) or None


def infer_missing_emails(people: list[dict], fmt: dict, min_confidence: float = 0.4, min_tested: int = 3) -> list[dict]:
    """Apply the detected address pattern to people without a verified email.

    Returns [{"name", "email_inferred"}] updates. Nothing is produced when the pattern is weak,
    ambiguous (needs a middle initial) or unknown - a wrong guess is worse than no guess.
    """
    pattern, domain = fmt.get("pattern"), fmt.get("domain")
    if (pattern not in PATTERNS or not domain or fmt.get("confidence", 0) < min_confidence
            or fmt.get("tested", 0) < min_tested):
        return []
    out = []
    for p in people:
        if p.get("email") or p.get("affiliation", "employee") != "employee":
            continue
        parts = _name_parts(p.get("name", ""))
        if not parts:
            continue
        first, last = (x.replace("-", "").replace("'", "") for x in parts)
        out.append({"name": p["name"], "email_inferred": f"{PATTERNS[pattern](first, last)}@{domain}"})
    return out


def baseline_findings(state: dict) -> list[dict]:
    """Deterministic findings computed from collected data (no LLM), so core risks are never missed."""
    out = []
    people = state.get("employees", [])
    staff = [p for p in people if p.get("affiliation", "employee") == "employee"]
    with_email = [p for p in staff if p.get("email")]
    with_phone = [p for p in staff if p.get("phone")]
    sec = state.get("email_security") or {}
    fmt = state.get("email_format") or {}

    if sec:
        sev = {"high": "high", "medium": "medium", "low": "info"}[sec["spoofability"]]
        out.append({
            "title": f"Email spoofability rated {sec['spoofability'].upper()} for {sec['domain']}",
            "severity": sev, "category": "email security", "source": "automated check",
            "evidence": f"SPF: {sec['spf'].get('record') or 'missing'} | DMARC: {sec['dmarc'].get('record') or 'missing'}. "
                        + " ".join(sec.get("reasons", [])),
            "recommendation": " ".join(hardening_steps(sec.get("spf") or {}, sec.get("dmarc") or {}))
                              or "Keep monitoring DMARC aggregate reports.",
        })
        if sec.get("senders"):
            out.append({
                "title": f"{len(sec['senders'])} third-party services may send mail as {sec['domain']}",
                "severity": "low", "category": "social engineering", "source": "automated check",
                "evidence": "SPF includes: " + ", ".join(sec["senders"]),
                "recommendation": "Review that every included sender is still needed; attackers can impersonate "
                                  "these vendors' notifications in phishing pretexts.",
            })
    subs = state.get("subdomains") or {}
    by_tag: dict[str, list[str]] = {}
    leaked = [h for h in subs.get("interesting", []) if h.get("private_ips")]
    if leaked:
        out.append({
            "title": "Public DNS reveals internal IP addresses",
            "severity": "low", "category": "infrastructure", "source": "automated check",
            "evidence": "; ".join(f"{h['host']} -> {', '.join(h['private_ips'])}" for h in leaked[:8]),
            "recommendation": "Serve internal records only from internal DNS (split-horizon); public records "
                              "with private addresses map out the internal network for an attacker.",
        })
    for h in subs.get("interesting", []):
        if h.get("live") is False:  # certificate name that no longer resolves publicly: stale, skip
            continue
        for t in h["tags"]:
            by_tag.setdefault(t, []).append(h["host"])
    exposed = {t: hosts for t, hosts in by_tag.items()
               if t in ("remote access", "non-production", "administration", "CI/CD", "source code", "database")}
    if exposed:
        out.append({
            "title": "Sensitive hostnames listed in Certificate Transparency logs",
            "severity": "medium" if {"remote access", "non-production"} & exposed.keys() else "low",
            "category": "infrastructure", "source": "automated check",
            "evidence": "; ".join(f"{t}: {', '.join(sorted(h)[:6])}{' ...' if len(h) > 6 else ''}"
                                  for t, h in sorted(exposed.items())),
            "recommendation": "Confirm each host is meant to be internet-facing; put remote-access and "
                              "non-production systems behind VPN/SSO with MFA, and decommission stale hosts.",
        })
    if fmt.get("pattern") and fmt.get("confidence", 0) >= 0.5:
        out.append({
            "title": "Predictable email address format",
            "severity": "medium", "category": "people exposure", "source": "automated check",
            "evidence": f"{fmt.get('description')} matched {fmt['matches']} of {fmt['tested']} verified addresses "
                        f"on {fmt.get('domain')}.",
            "recommendation": "Assume addresses are guessable: enforce MFA everywhere, rate-limit and monitor "
                              "login/password-spray attempts, and train staff on targeted phishing.",
        })
    if len(with_email) >= 10:
        out.append({
            "title": f"{len(with_email)} staff email addresses and {len(with_phone)} direct phone numbers published",
            "severity": "medium" if len(with_email) >= 25 else "low", "category": "people exposure",
            "source": "automated check",
            "evidence": f"Collected from {len({p['source_url'] for p in with_email})} public pages.",
            "recommendation": "Publish role mailboxes/phone lines instead of personal ones where possible; "
                              "vishing and phishing awareness training for listed staff.",
        })
    removed = [c for c in (state.get("wayback") or {}).get("checked", []) if c.get("status") == "removed"]
    if removed:
        from .tools.wayback import is_sensitive

        sensitive = [c for c in removed if is_sensitive(c["url"])]
        out.append({
            "title": f"{len(removed)} removed pages/documents are still readable in public web archives",
            "severity": "medium" if sensitive else "low", "category": "document exposure", "source": "automated check",
            "evidence": "; ".join(f"{c['url']} (archived {c['timestamp'][:4]}: {c['archive_url']})"
                                  for c in removed[:5]),
            "recommendation": "Assume deleted pages are still public. Review archived directories and documents "
                              "for sensitive content; request removal from the Internet Archive where needed and "
                              "rotate anything they reveal (procedures, phone trees, account names).",
        })
    hits = state.get("injection_hits") or []
    if hits:
        urls = list(dict.fromkeys(h["url"] for h in hits))
        out.append({
            "title": "Target pages contain instructions aimed at AI tools (prompt injection)",
            "severity": "info", "category": "LLM security", "source": "automated check",
            "evidence": f"{len(hits)} passage(s) on {len(urls)} page(s), e.g. \"{hits[0]['snippet'][:160]}\" "
                        f"({hits[0]['url']})",
            "recommendation": "Confirm whether this text is intentional (an AI honeypot/canary or anti-scraping "
                              "measure) or planted by an attacker in a compromised CMS. The tool fenced it as "
                              "data, so it did not steer this assessment.",
        })
    hvt = high_value_targets(state.get("employees", []))
    reachable = {c: [p for p in ps if p.get("email") or p.get("phone")] for c, ps in hvt.items()}
    if sum(len(v) for v in reachable.values()) >= 3:
        out.append({
            "title": f"{sum(len(v) for v in reachable.values())} high-value social-engineering targets with "
                     "published contact details",
            "severity": "medium", "category": "people exposure", "source": "automated check",
            "evidence": "; ".join(f"{c}: {len(ps)} (e.g. {', '.join(p['name'] for p in ps[:3])})"
                                  for c, ps in sorted(reachable.items(), key=lambda kv: -len(kv[1])) if ps),
            "recommendation": "Give these groups targeted phishing/vishing training; require out-of-band "
                              "verification for payment changes, password resets and data requests; "
                              "use phishing-resistant MFA for IT and finance accounts.",
        })
    from .doc_meta import summarize_metadata

    meta = summarize_metadata(state.get("documents", []))
    if meta["usernames"] or meta["authors"]:
        out.append({
            "title": "Document metadata reveals author names / account names",
            "severity": "medium" if meta["usernames"] else "low", "category": "document exposure",
            "source": "automated check",
            "evidence": "; ".join(filter(None, [
                f"account-style authors: {', '.join(meta['usernames'])}" if meta["usernames"] else "",
                f"named authors: {', '.join(meta['authors'])}" if meta["authors"] else ""])),
            "recommendation": "Strip metadata (Author, Last Modified By) before publishing documents, e.g. "
                              "Word 'Inspect Document' or an automated PDF sanitizer in the CMS upload step.",
        })
    if meta["software"]:
        out.append({
            "title": "Document metadata reveals internal software versions",
            "severity": "low", "category": "infrastructure", "source": "automated check",
            "evidence": ", ".join(meta["software"]),
            "recommendation": "Strip Creator/Producer metadata; keep office software patched since versions "
                              "help attackers craft malicious-document lures.",
        })
    for d in state.get("documents", []):
        if d.get("sensitivity") == "high":
            out.append({
                "title": f"Sensitive internal document publicly accessible: {d['title']}",
                "severity": "high", "category": "document exposure", "source": "automated check",
                "evidence": d["url"] + " | " + "; ".join(d.get("security_relevant_items", [])[:3]),
                "recommendation": "Move internal procedures behind authentication (SSO intranet) and remove "
                                  "outdated copies.",
            })
    out += superseded_documents(state.get("documents", []))
    return out


def _doc_key(d: dict) -> str:
    """Same document, any version: the title, or the file name without dates, versions and separators."""
    from urllib.parse import unquote, urlparse

    def strip_versions(text: str) -> str:  # dates and version markers go, other numbers (Policy 501) stay
        text = re.sub(r"(?<!\d)(19|20)\d{2}([-_.]?\d{2}){0,2}(?!\d)|\bv\d+(\.\d+)*\b|\brev(ision)?[-_ ]?\d+",
                      " ", text.lower())
        return re.sub(r"[^a-z0-9]+", "", text)

    name = unquote(urlparse(d.get("url") or "").path.rstrip("/").rsplit("/", 1)[-1])
    name = re.sub(r"\.(pdf|docx?|xlsx?|pptx?)$", "", name, flags=re.I)
    title = strip_versions(d.get("title") or "")
    return title if len(re.sub(r"\d", "", title)) >= 6 else strip_versions(name)


def _doc_date(d: dict) -> str:
    created = (d.get("metadata") or {}).get("created") or ""
    m = re.search(r"(19|20)\d{2}", created) or re.search(r"(19|20)\d{2}", d.get("url") or "")
    return m.group(0) if m else "undated"


def superseded_documents(documents: list[dict]) -> list[dict]:
    """A finding per document published in several versions: the old ones still describe procedures,
    which helps an attacker sound like an insider and leaves staff unsure which rules apply."""
    groups: dict[str, list[dict]] = {}
    for d in documents:
        if d.get("doc_type") == "other":
            continue
        key = _doc_key(d)
        if len(re.sub(r"\d", "", key)) >= 4:
            groups.setdefault(key, []).append(d)
    out = []
    for docs in groups.values():
        if len(docs) < 2:
            continue
        docs = sorted(docs, key=_doc_date)
        sens = {d.get("sensitivity") for d in docs[:-1]}
        out.append({
            "title": f"{len(docs)} versions of '{docs[-1].get('title') or 'a document'}' are public",
            "severity": "medium" if sens & {"high", "medium"} else "low",
            "category": "document exposure", "source": "automated check",
            "evidence": "; ".join(f"{_doc_date(d)}: {d['url']}" for d in docs),
            "recommendation": "Remove or redirect superseded versions so only the current one is public; old "
                              "copies let a caller quote procedures staff may still half-remember.",
        })
    return out
