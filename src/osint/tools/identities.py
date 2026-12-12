"""Professional identities that people publish on purpose: ORCID iDs and Gravatar profiles.

Ethics and scope (see README "Ethics"):
  * Only people the run already found on the client's own site, and only employees (not affiliates,
    students or advisory boards).
  * ORCID: one query for every public ORCID record that lists the organization as an affiliation; a
    person is matched only on an exact first + last name and only when exactly one record matches.
    ORCID is a public registry that researchers join to be found.
  * Gravatar: looked up only by the person's in-scope *work* email (as a SHA-256 hash, as every email
    client does). An avatar becomes the photo only when the client's own site had none. From the
    profile, only professional accounts the person verified (LinkedIn, GitHub, ORCID...) are kept;
    personal social accounts are dropped.
  * Nothing is sent to the target; every call is a third-party lookup recorded in the audit log.
  * No scraping of LinkedIn, Google Scholar or social networks, and no searching for people by name
    on social media.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import requests

from ..audit import AUDIT
from .. import cancel
from ..config import SETTINGS

ORCID_SEARCH = "https://pub.orcid.org/v3.0/expanded-search/"
GRAVATAR_AVATAR = "https://gravatar.com/avatar/{h}?d=404&s=200"
GRAVATAR_PROFILE = "https://api.gravatar.com/v3/profiles/{h}"
ORCID_ON = os.getenv("OSINT_ORCID", "1") != "0"
GRAVATAR_ON = os.getenv("OSINT_GRAVATAR", "1") != "0"
GRAVATAR_LIMIT = int(os.getenv("OSINT_GRAVATAR_LIMIT", "150"))
ORCID_MAX = 2000
# Verified accounts kept from a Gravatar profile: work/professional identities only.
PROFESSIONAL = {"linkedin", "github", "gitlab", "orcid", "stackoverflow", "researchgate", "google scholar"}
TIMEOUT = 20


class IdentityError(RuntimeError):
    pass


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()


def name_key(name: str) -> tuple[str, str] | None:
    """('Dr. Jane Q. Doe-Smith') -> ('jane', 'doesmith'): first and last name tokens, honorifics dropped."""
    toks = [t for t in re.findall(r"[a-z][a-z'\-]*", _norm(name))
            if t.strip("'-") not in {"dr", "mr", "mrs", "ms", "prof", "jr", "sr", "ii", "iii", "phd", "hon"}]
    toks = [re.sub(r"['\-]", "", t) for t in toks if len(t.strip("'-")) > 1]
    return (toks[0], toks[-1]) if len(toks) >= 2 else None


# ----------------------------------------------------------------------------- ORCID

def orcid_affiliated(org_name: str, session: requests.Session | None = None) -> list[dict]:
    """Every public ORCID record that lists `org_name` as an affiliation (one or two requests)."""
    s = session or requests.Session()
    out: list[dict] = []
    start = 0
    while start < ORCID_MAX:
        q = f'affiliation-org-name:"{org_name.replace(chr(34), "")}"'
        try:
            r = cancel.run(s.get, ORCID_SEARCH, params={"q": q, "rows": 1000, "start": start},
                      headers={"Accept": "application/json", "User-Agent": SETTINGS.user_agent}, timeout=TIMEOUT)
        except requests.RequestException as e:
            AUDIT.record("third-party", ORCID_SEARCH, "error", type(e).__name__, "pub.orcid.org")
            raise IdentityError(f"ORCID lookup failed: {e}") from e
        AUDIT.record("third-party", f"{ORCID_SEARCH}?q={q}", f"HTTP {r.status_code}", "ORCID affiliation search",
                     "pub.orcid.org")
        if r.status_code != 200:
            raise IdentityError(f"ORCID lookup failed: HTTP {r.status_code}")
        data = r.json()
        rows = data.get("expanded-result") or []
        out += [{"orcid": x.get("orcid-id"), "given": x.get("given-names") or "", "family": x.get("family-names") or "",
                 "institutions": x.get("institution-name") or []} for x in rows if x.get("orcid-id")]
        start += 1000
        if start >= int(data.get("num-found") or 0) or not rows:
            break
    return out


def match_orcid(people: list[dict], records: list[dict], org_name: str) -> dict[str, str]:
    """{person name: orcid URL} for unambiguous exact-name matches affiliated with the organization."""
    org = _norm(org_name)
    by_key: dict[tuple[str, str], list[str]] = {}
    for rec in records:
        if org and not any(org in _norm(i) for i in rec["institutions"]):
            continue
        key = name_key(f"{rec['given']} {rec['family']}")
        if key:
            by_key.setdefault(key, []).append(rec["orcid"])
    out = {}
    for p in people:
        key = name_key(p.get("name", ""))
        ids = sorted(set(by_key.get(key, []))) if key else []
        if len(ids) == 1:  # two records with the same name: ambiguous, skip
            out[p["name"]] = f"https://orcid.org/{ids[0]}"
    return out


# ----------------------------------------------------------------------------- Gravatar

def email_hash(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode()).hexdigest()


def gravatar(email: str, session: requests.Session | None = None) -> dict:
    """{'photo_url': str|None, 'accounts': [url]} for a work email. Network errors -> empty result."""
    s = session or requests.Session()
    h = email_hash(email)
    headers = {"User-Agent": SETTINGS.user_agent}
    out = {"photo_url": None, "accounts": []}
    try:
        r = s.get(GRAVATAR_AVATAR.format(h=h), headers=headers, timeout=TIMEOUT, stream=True)
        r.close()
    except requests.RequestException as e:
        AUDIT.record("third-party", f"gravatar avatar {h[:12]}...", "error", type(e).__name__, "gravatar.com")
        return out
    AUDIT.record("third-party", f"gravatar avatar {h[:12]}...", f"HTTP {r.status_code}", "hashed work email",
                 "gravatar.com")
    if r.status_code != 200:
        return out  # no Gravatar for this address: skip the profile call too
    out["photo_url"] = GRAVATAR_AVATAR.format(h=h).replace("d=404&", "")
    try:
        p = s.get(GRAVATAR_PROFILE.format(h=h), headers=headers, timeout=TIMEOUT)
        AUDIT.record("third-party", f"gravatar profile {h[:12]}...", f"HTTP {p.status_code}", "hashed work email",
                     "api.gravatar.com")
        if p.status_code == 200:
            out["accounts"] = professional_accounts(p.json())
    except (requests.RequestException, ValueError):
        pass
    return out


def professional_accounts(profile: dict) -> list[str]:
    """Verified accounts from a Gravatar profile, professional networks only."""
    keep = []
    for acc in profile.get("verified_accounts") or []:
        kind = _norm(acc.get("service_label") or acc.get("service_type") or "")
        url = acc.get("url") or ""
        if url.startswith("https://") and any(k in kind for k in PROFESSIONAL) and not acc.get("is_hidden"):
            keep.append(url)
    return keep


# ----------------------------------------------------------------------------- entry point

def lookup(employees: list[dict], org_name: str, scope: str) -> tuple[list[dict], list[str], list[str]]:
    """(employee updates, log lines, errors). Only employees; Gravatar only for in-scope emails."""
    from .crawler import scope_domains

    domains = scope_domains(scope)
    staff = [e for e in employees if e.get("affiliation", "employee") == "employee"]
    updates: dict[str, dict] = {}
    log, errors = [], []

    if ORCID_ON and org_name and staff:
        cancel.check()
        try:
            records = orcid_affiliated(org_name)
            found = match_orcid(staff, records, org_name)
            for name, url in found.items():
                updates.setdefault(name, {"name": name, "social_links": []})["social_links"].append(url)
            log.append(f"ORCID: {len(records)} public records affiliated with {org_name}; "
                       f"{len(found)} matched staff by exact name.")
        except IdentityError as e:
            errors.append(str(e))

    if GRAVATAR_ON and GRAVATAR_LIMIT > 0:
        todo = [e for e in staff if e.get("email") and
                any(e["email"].lower().endswith("@" + d) or e["email"].lower().endswith("." + d) for d in domains)]
        todo = todo[:GRAVATAR_LIMIT]
        with requests.Session() as s, ThreadPoolExecutor(max_workers=4) as pool:
            def one(e: dict) -> tuple[dict, dict]:
                cancel.check()
                return e, gravatar(e["email"], s)

            results = list(pool.map(one, todo))
        photos = accounts = 0
        for emp, g in results:
            upd = updates.setdefault(emp["name"], {"name": emp["name"], "social_links": []})
            if g["photo_url"] and not emp.get("photo_url"):
                upd["photo_url"], upd["photo_source"] = g["photo_url"], "gravatar"
                photos += 1
            new = [a for a in g["accounts"] if a not in (emp.get("social_links") or [])]
            upd["social_links"] += new
            accounts += len(new)
        if todo:
            log.append(f"Gravatar: checked {len(todo)} work emails; {photos} photos for people without one on "
                       f"the site, {accounts} verified professional accounts.")
    out = [u for u in updates.values() if u.get("social_links") or u.get("photo_url")]
    return out, log, errors
