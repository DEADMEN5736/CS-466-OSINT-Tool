"""LangGraph workflow: address -> organization -> website -> pages -> structured intel -> Excel.

    validate_input ──(invalid)──────────────────────────────► fail
         │
      geocode ──(website known from OpenStreetMap)──┐
         │ (needs search)                           │
    resolve_target ──(no website found)─────────────┼──────► fail
         │                                          │
         └─────────────► infra_recon ◄──────────────┘   (DNS: MX / SPF / DMARC)
                             │
                          discover ──(nothing found)──────┐
                ┌────────────┴────────────┐               │
         extract_people          analyze_documents        │   (parallel branches)
                │                         │               │
         enrich_profiles (no LLM)         │               │
                └────────────┬────────────┘               │
                         summarize ◄──────────────────────┘
                             │
                        build_index ──► Chroma vector store (RAG)
                             │
                           export ──► Excel (.xlsx)
"""

from __future__ import annotations

import difflib
import math
import operator
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from . import analysis, attack
from .config import SETTINGS, ConfigError, require_keys
from .export import person_exposure, save_run, write_report
from . import photos
from .audit import AUDIT
from .privacy import purge_old_runs, redact_state
from .docx_report import write_docx
from .prefilter import focus_document_text, people_windows
from .pretext import pretext_risks
from .orgchart import direct_reports, infer_org_chart
from .audit import describe as describe_audit
from .history import describe as describe_changes
from .history import diff_runs, previous_run
from . import llm as llm_mod
from .llm import LLM_WORKERS, USAGE, LLMDisabled, invoke_structured
from .doc_meta import pdf_metadata
from .office import OfficeError, office_metadata, office_to_text
from .enrich import extract_profile_contacts, merge_people
from .media import associate_media
from .rag import build_index as rag_build_index, clean_questions, suggest_questions
from .models import (
    DocumentAnalysis,
    DocumentRecord,
    EmployeeRecord,
    OrgCandidate,
    PageExtraction,
    SEVERITY_ORDER,
    ReconSummary,
    RoleContactRecord,
    TargetCompany,
)
from .tools.crawler import (
    DOC_KEYWORDS,
    PEOPLE_KEYWORDS,
    FetchError,
    OutOfScopeError,
    ScopedFetcher,
    in_scope,
    is_crawlable,
    parse_sitemap,
    pdf_to_text,
    people_page_score,
    pick_diverse,
    profile_folders,
    _INTERNAL_SUFFIXES,
    registered_domain,
    scope_domains,
    scope_label,
    score_url,
)
from .tools import crawler as crawler_mod
from .tools.dns_recon import DNSLookupError, email_security
from .guard import UNTRUSTED_NOTE, fence, scan
from . import heuristic
from .tools.subdomains import SubdomainError, enumerate_subdomains
from .tools.geocode import GeocodeError, geocode_address
from .tools import identities, wayback
from . import cancel
from .tools import search as search_mod
from .tools.search import SearchError, SearchUnavailable, web_search


# --------------------------------------------------------------------------- state

class ReconState(TypedDict, total=False):
    # inputs
    address: str | None
    company_name: str | None
    website: str | None  # in-scope site from the engagement letter; skips target guessing
    authorized: bool
    max_pages: int
    # geocode / target
    location: dict
    candidates: list[dict]
    target: dict
    scope_domain: str  # the primary registered domain (names files, DNS checks, archive lookups)
    extra_domains: list[str]  # other domains the client owns, from the operator (in scope for the crawl)
    crawl_scope: str  # every in-scope domain, comma-separated (what the fetcher enforces)
    email_security: dict
    subdomains: dict
    # discovery
    people_urls: list[str]
    doc_urls: list[str]
    people_backup: list[str]  # next-best URLs, used when a selected page is skipped (error, not HTML, duplicate)
    doc_backup: list[str]
    # results (lists merged across parallel branches)
    employees: Annotated[list[dict], merge_people]  # merged by name, so enrichment can fill gaps
    role_contacts: Annotated[list[dict], operator.add]
    org_socials: Annotated[list[dict], operator.add]
    documents: Annotated[list[dict], operator.add]
    pages_visited: Annotated[list[dict], operator.add]
    corpus: Annotated[list[dict], operator.add]  # raw text of every page/document, for RAG
    errors: Annotated[list[str], operator.add]
    injection_hits: Annotated[list[dict], operator.add]
    audit: list[dict]  # every network request of the run (osint/audit.py)
    audit_summary: dict
    wayback: dict  # {archived, checked:[{url, kind, status, archive_url}]} (tools/wayback.py)
    org_chart: list[dict]  # inferred reporting lines (osint/orgchart.py)
    pretexts: list[dict]  # defensive social-engineering scenario analysis (osint/pretext.py)
    docx_report_path: str | None  # executive report (Word)
    redacted_report_path: str | None  # shareable copy with contact details masked
    timings: Annotated[list[dict], operator.add]  # [{node, seconds}] wall-clock per node  # prompt-injection-like text found on target pages
    log: Annotated[list[str], operator.add]
    # final
    email_format: dict
    index_path: str
    index_chunks: int
    summary: dict
    report_path: str
    llm_usage: str
    changes: dict
    status: Literal["ok", "failed"]


_fetchers: dict[str, ScopedFetcher] = {}
_fetchers_lock = threading.Lock()


def _fetcher(scope: str) -> ScopedFetcher:
    """One shared fetcher per domain so parallel branches share the same rate limit."""
    with _fetchers_lock:
        if scope not in _fetchers:
            _fetchers[scope] = ScopedFetcher(scope)
        return _fetchers[scope]


def _reset_fetchers() -> None:
    """Start of a run: fresh fetchers, so robots.txt is read again.

    A fetcher keeps robots.txt verdicts for its lifetime, and an unreachable robots.txt means
    "disallow everything" (RFC 9309). Kept for the whole process, one robots.txt timeout during one
    run blocked that site for every later run until the Streamlit app was restarted. (The on-disk
    response cache is separate and still serves repeat runs.)"""
    with _fetchers_lock:
        _fetchers.clear()


def _similar(a: str, b: str) -> float:
    a, b = a.lower().strip(), b.lower().strip()
    if a in b or b in a:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


# --------------------------------------------------------------------------- nodes

def _unsafe_target(website: str | None) -> str | None:
    """Reason a proposed target website must not be crawled (SSRF guard), or None if it is fine."""
    if not website or not crawler_mod.SSRF_GUARD:
        return None
    ok, why = crawler_mod.host_is_public(urlparse(website).hostname or "")
    return None if ok else f"Target website refused (not a public internet host): {why}"


def validate_input(state: ReconState) -> dict:
    """Guardrail node: reject empty/garbage input and require an explicit authorization ack.

    Any one of address, company name or website is enough. A URL typed into the address or
    company field is treated as the website, since that is clearly what the operator meant.
    """
    address = (state.get("address") or "").strip() or None
    company = (state.get("company_name") or "").strip() or None
    website = (state.get("website") or "").strip() or None
    notes = []
    for field in ("address", "company"):
        value = address if field == "address" else company
        if value and _looks_like_website(value):
            if not website:
                website = value
                notes.append(f"{value!r} looks like a website, so it is used as the in-scope website.")
            if field == "address":
                address = None
            else:
                company = None
    problems = []
    if not state.get("authorized"):
        problems.append("Authorization not confirmed. Only run reconnaissance against targets you are permitted to assess.")
    if not (address or company or website):
        problems.append("Enter at least one of: street address, company name or website.")
    if address and len(address) < 5:
        problems.append("Address is too short.")
    elif address and len(address) > 300:
        problems.append("Address is too long (max 300 characters).")
    if company and len(company) > 120:
        problems.append("Company name is too long.")
    if website:
        website = TargetCompany.normalize_website(website)
        host = urlparse(website).hostname or ""
        if "." not in host or len(website) > 200 or any(ch in website for ch in " @\\"):
            problems.append(f"Website {website!r} is not a valid site URL (e.g. https://www.example.com).")
    extras, extra_problems = parse_extra_domains(state.get("extra_domains"))
    problems += extra_problems
    if llm_mod.NO_LLM and not website:
        problems.append("No-LLM mode needs the in-scope website: finding the target from an address or a "
                        "name is done by the LLM.")
    try:
        require_keys(need_llm=not llm_mod.NO_LLM)
    except ConfigError as e:
        problems.append(str(e))
    USAGE.reset()
    AUDIT.reset()
    search_mod.reset()
    _reset_fetchers()
    if problems:
        return {"status": "failed", "errors": problems, "log": ["Input rejected: " + " ".join(problems)]}
    return {"address": address, "company_name": company, "website": website, "status": "ok",
            "extra_domains": extras, "max_pages": int(state.get("max_pages") or SETTINGS.max_pages),
            "log": notes + ["Input accepted: " + ", ".join(
                f"{k}={v!r}" for k, v in (("address", address), ("company", company), ("website", website),
                                          ("extra domains", ", ".join(extras))) if v)]}


MAX_EXTRA_DOMAINS = 5
# Shared hosting, cloud and big-platform domains: a client's subdomain there does not make the whole
# platform theirs, and registered_domain() would widen the scope to every tenant.
SHARED_PLATFORMS = frozenset({
    "github.io", "gitlab.io", "wordpress.com", "blogspot.com", "wixsite.com", "squarespace.com", "weebly.com",
    "netlify.app", "vercel.app", "herokuapp.com", "azurewebsites.net", "cloudfront.net", "amazonaws.com",
    "web.app", "firebaseapp.com", "pages.dev", "sharepoint.com", "google.com", "microsoft.com", "gmail.com",
    "outlook.com", "facebook.com", "instagram.com", "linkedin.com", "twitter.com", "x.com", "youtube.com",
    "tiktok.com", "medium.com", "substack.com", "notion.site", "carrd.co", "godaddysites.com",
})
_DOMAIN_RE = re.compile(r"^(?=.{4,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


def parse_extra_domains(value) -> tuple[list[str], list[str]]:
    """Operator-supplied extra domains (list or comma/space separated) -> (registered domains, problems).

    Only the operator can widen the scope: domains are never added from page content or search results.
    """
    if not value:
        return [], []
    items = value if isinstance(value, (list, tuple)) else re.split(r"[,\s]+", str(value))
    out, problems = [], []
    for raw in (str(i).strip() for i in items):
        if not raw:
            continue
        host = (urlparse(raw).hostname if "://" in raw else raw.split("/")[0]) or ""
        host = host.lower().strip(".")
        if not _DOMAIN_RE.match(host) or host.endswith(_INTERNAL_SUFFIXES):
            problems.append(f"Extra domain {raw!r} is not a valid public domain name.")
            continue
        domain = registered_domain(host)
        if domain in SHARED_PLATFORMS:  # 'team.github.io' would put every GitHub Pages site in scope
            problems.append(f"Extra domain {raw!r} is a shared platform ({domain}); it cannot be put in scope.")
            continue
        if domain not in out:
            out.append(domain)
    if len(out) > MAX_EXTRA_DOMAINS:
        problems.append(f"At most {MAX_EXTRA_DOMAINS} extra domains per run.")
    return out, problems


def _looks_like_website(value: str) -> bool:
    """'https://x.com', 'www.x.com' or 'x.edu' - not 'St. Louis' or '1501 W Bradley Ave.'."""
    v = value.strip().lower()
    if v.startswith(("http://", "https://", "www.")):
        return True
    return " " not in v and bool(re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}(/\S*)?", v))


def _operator_target(state: ReconState) -> dict:
    """Target fixed by the operator (engagement scope): used as-is, never second-guessed by map data or the LLM."""
    website = state.get("website")
    if not website:
        return {}
    if why := _unsafe_target(website):
        return {"status": "failed", "errors": [why], "log": [f"Operator website {website} rejected: {why}"]}
    name = state.get("company_name") or registered_domain(website)
    return {"target": TargetCompany(name=name, website=website, confidence="high",
                                    reasoning="Provided by the operator as the in-scope website.").model_dump(),
            "log": [f"Target fixed by operator: {name} -> {website} (map data and search are not used to choose it)."]}


def geocode(state: ReconState) -> dict:
    """Locate the address on the map, or the company by name when no address was given."""
    fixed = _operator_target(state)
    address, company = state.get("address"), state.get("company_name")
    if not address and not company:  # website only: nothing to look up on the map
        return {"location": {}, "candidates": [], **{k: v for k, v in fixed.items() if k != "log"},
                "log": ["No address or company given - map lookup skipped."] + fixed.get("log", [])}
    try:
        geo = geocode_address(address, company) if address else geocode_address(company)
    except GeocodeError as e:
        out = {"location": {}, "candidates": [], "errors": [str(e)], "log": [f"Geocoding failed: {e}"]}
        if fixed:
            out.update({k: v for k, v in fixed.items() if k not in ("log", "errors")})
            out["errors"] += fixed.get("errors", [])
            out["log"] += fixed["log"]
        return out

    cands = [c.model_dump() for c in geo.candidates]
    update: dict[str, Any] = {
        "location": {"lat": geo.lat, "lon": geo.lon, "display_name": geo.display_name},
        "candidates": cands,
        "log": [f"Geocoded to {geo.display_name} ({geo.lat:.5f}, {geo.lon:.5f}); "
                f"{len(cands)} organization(s) on the map nearby, {sum(1 for c in cands if c['website'])} with websites."],
    }

    # Can we pick the target straight from map data (no LLM/search needed)?
    company = state.get("company_name")
    with_site = [OrgCandidate(**c) for c in cands if c["website"]]
    chosen = None
    if company:
        scored = sorted(with_site, key=lambda c: _similar(company, c.name), reverse=True)
        if scored and _similar(company, scored[0].name) >= 0.8:
            chosen = scored[0]
    elif with_site and (with_site[0].distance_m or 0) <= 50:
        chosen = with_site[0]
    if fixed:
        update.update({k: v for k, v in fixed.items() if k not in ("log", "errors")})
        update["errors"] = fixed.get("errors", [])
        update["log"] += fixed["log"]
        return update
    if chosen and (why := _unsafe_target(chosen.website)):
        update["log"].append(f"Map website {chosen.website} rejected: {why}; falling back to search.")
        chosen = None
    if chosen:
        update["target"] = TargetCompany(name=chosen.name, website=chosen.website, confidence="high",
                                         reasoning="Matched directly from OpenStreetMap data "
                                                   + ("at this address." if address else "for this name.")).model_dump()
        update["log"].append(f"Target identified from map data: {chosen.name} -> {chosen.website}")
    return update


def resolve_target(state: ReconState) -> dict:
    """Agentic step: web search + LLM reasoning to decide which organization / website is the target."""
    company, given = state.get("company_name"), state.get("address")
    located = state.get("location", {}).get("display_name")
    if company and given:
        queries = [f"{company} {located or given} official website"]
    elif company:
        queries = [f"{company} official website"]
    else:
        queries = [f"company office located at {given}"]
    results, errors = [], []
    for q in queries:
        try:
            results += web_search(q, max_results=6)
        except SearchUnavailable as e:  # bad key / plan used up: say so once, stop searching
            if not e.repeat:
                errors.append(str(e))
            break
        except SearchError as e:
            errors.append(str(e))
    cands = state.get("candidates", [])[:10]
    if not results and not cands:
        return {"errors": errors + ["No search results or map candidates to identify the target."],
                "log": ["Could not resolve target organization."]}

    prompt = (
        "You are assisting an authorized OSINT reconnaissance engagement. Identify the organization the user is "
        "targeting and its OFFICIAL website root URL (not a directory, review, social media or news site).\n\n"
        "Use whatever the user gave; fields marked (not given) are unknown. Prefer the closest match to "
        "everything that was given.\n"
        f"Street address: {given or '(not given)'}\nMap location: {located or '(not found)'}\n"
        f"Company name given by user: {company or '(not given - choose the most prominent organization at this address)'}\n\n"
        f"Organizations on the map near that location:\n" +
        "\n".join(f"- {c['name']} ({c['category']}) website={c['website']} distance={c['distance_m']}m" for c in cands) +
        f"\n\n{UNTRUSTED_NOTE}\nWeb search results:\n" +
        fence("\n".join(f"- {r['title']} | {r['url']} | {r['content'][:200]}" for r in results), "search_results") +
        "\n\nIf no official website can be determined, set website to null and confidence to low."
    )
    try:
        target: TargetCompany = invoke_structured(TargetCompany, prompt)
    except Exception as e:
        return {"errors": errors + [f"LLM failed while resolving target: {e}"], "log": ["LLM target resolution failed."]}
    if target.website and target.confidence == "low":
        # A wrong guess means crawling an organization nobody authorized - stop and let the operator decide.
        why = (f"Target uncertain: the best guess is {target.name} ({target.website}) but confidence is low. "
               "Re-run with the in-scope website (--website / 'Website' field) or a company name.")
        return {"target": {**target.model_dump(), "website": None, "guess": target.website},
                "errors": errors + [why],
                "log": [f"LLM guessed {target.name} -> {target.website} with LOW confidence; not crawling. "
                        f"Reason: {target.reasoning}"]}
    unsafe = _unsafe_target(target.website)
    if unsafe:  # e.g. search results / page text steering the LLM towards an internal address
        return {"target": {**target.model_dump(), "website": None}, "errors": errors + [unsafe],
                "log": [f"LLM proposed {target.website}, rejected: {unsafe}"]}
    return {"target": target.model_dump(), "errors": errors,
            "log": [f"LLM resolved target: {target.name} -> {target.website} ({target.confidence}): {target.reasoning}"]}


def infra_recon(state: ReconState) -> dict:
    """Passive infrastructure recon: DNS email posture + subdomains from Certificate Transparency.

    Both lookups go to third-party public services (DNS resolvers, crt.sh), never to the target.
    Each is optional - a failure is logged and the run continues.
    """
    domain = registered_domain(state["target"]["website"])
    if crawler_mod.is_bare_host(domain):  # lab target such as http://127.0.0.1:8080/ (SSRF guard off)
        return {"email_security": {}, "subdomains": {},
                "log": [f"Target {domain} has no domain name: DNS email checks and certificate logs skipped."]}
    out: dict[str, Any] = {"errors": [], "log": []}
    try:
        sec = email_security(domain)
        out["email_security"] = sec
        out["log"].append(f"Email: {sec['provider']}; SPF {sec['spf']['all'] or 'missing'}; "
                          f"DMARC {sec['dmarc']['policy'] or 'missing'} -> spoofability {sec['spoofability'].upper()}; "
                          f"{len(sec['senders'])} authorized third-party senders.")
    except DNSLookupError as e:
        out["email_security"] = {}
        out["errors"].append(str(e))
        out["log"].append("Email security lookup failed.")
    try:
        subs = enumerate_subdomains(domain)
        out["subdomains"] = subs
        out["log"].append(f"Certificate Transparency: {subs['count']} hostnames, "
                          f"{len(subs['interesting'])} interesting (remote access, SSO, non-production...).")
    except SubdomainError as e:
        out["subdomains"] = {}
        out["errors"].append(str(e))
        out["log"].append("Subdomain lookup (crt.sh) unavailable - skipped.")
    return out


def archive_recon(state: ReconState) -> dict:
    """Pages/documents removed from the site but still served by the Wayback Machine.

    The archive lookup goes to archive.org; only a bounded sample (OSINT_WAYBACK_CHECK) is re-checked
    on the live site, through the same scoped, rate-limited, robots-aware fetcher as the crawl.
    """
    if wayback.CHECK_LIMIT <= 0:
        return {"log": ["Web archive check disabled (OSINT_WAYBACK_CHECK=0)."]}
    scope = registered_domain(state["target"]["website"])
    if crawler_mod.is_bare_host(scope):
        return {"log": [f"Web archive check skipped: target {scope} has no domain name."]}
    try:
        archived = wayback.archived_urls(scope)
    except wayback.WaybackError as e:
        return {"wayback": {}, "errors": [str(e)], "log": ["Web archive lookup unavailable - skipped."]}
    checked = wayback.check_removed(_fetcher(scope), wayback.pick_for_check(archived))
    removed = [c for c in checked if c["status"] == "removed"]
    return {"wayback": {"archived": len(archived), "checked": checked},
            "log": [f"Web archive: {len(archived)} archived people/document URLs; re-checked {len(checked)} "
                    f"on the live site, {len(removed)} removed but still readable in the archive."]}


def discover(state: ReconState) -> dict:
    """Build a prioritized list of in-scope pages: homepage links + sitemaps + scoped web search."""
    target = state["target"]
    root = target["website"].rstrip("/") + "/"
    primary = registered_domain(root)
    extras = [d for d in state.get("extra_domains") or [] if d != primary]
    scope = ",".join([primary] + extras)  # crawl scope: the primary domain plus operator-listed ones
    fetcher = _fetcher(scope)
    errors, log = [], [f"Scope locked to {scope_label(scope)} (robots.txt honored, {SETTINGS.request_delay}s between requests)."]
    found: dict[str, int] = {}  # url -> bonus

    def add(url: str, bonus: int = 0):
        if in_scope(url, scope) and is_crawlable(url):
            found[url] = max(found.get(url, 0), bonus)

    # 1. homepage links (primary site, then each extra domain's www. or bare homepage)
    try:
        home = fetcher.fetch_page(root)
        for link in home.links:
            add(link)
        log.append(f"Homepage: {len(home.links)} links.")
    except (FetchError, OutOfScopeError) as e:
        errors.append(str(e))
    for d in extras:
        for candidate in (f"https://www.{d}/", f"https://{d}/"):
            try:
                home = fetcher.fetch_page(candidate)
            except (FetchError, OutOfScopeError) as e:
                errors.append(str(e))
                continue
            add(home.url)
            for link in home.links:
                add(link)
            log.append(f"Extra domain {d}: {len(home.links)} homepage links.")
            break

    # 2. sitemaps (pick the most relevant child sitemaps from an index)
    try:
        sitemaps = fetcher.sitemaps_from_robots(root) or [root + "sitemap.xml"]
        queue, fetched = list(sitemaps), 0
        while queue and fetched < 5:
            sm = queue.pop(0)
            try:
                children, pages = parse_sitemap(fetcher.get(sm, timeout=SETTINGS.sitemap_timeout).text)
            except (FetchError, OutOfScopeError) as e:
                errors.append(f"Sitemap skipped: {e}")
                continue
            fetched += 1
            ranked = sorted(children, key=lambda u: -(score_url(u, PEOPLE_KEYWORDS) + score_url(u, DOC_KEYWORDS)
                                                       + (2 if "page" in u else 0)))
            queue += [c for c in ranked if score_url(c, PEOPLE_KEYWORDS) + score_url(c, DOC_KEYWORDS) > 0 or "page" in c][:4]
            for p in pages:
                add(p)
        log.append(f"Sitemaps read: {fetched}.")
    except Exception as e:  # sitemaps are optional
        errors.append(f"Sitemap discovery failed: {e}")

    # 3. scoped web search (Tavily restricted to the target's domain)
    org = target["name"]
    searches = [
        (f"{org} staff directory", "people"),
        (f"{org} leadership team contact", "people"),
        (f"{org} employee handbook", "doc"),
        (f"{org} faculty staff handbook policy pdf", "doc"),
        (f"{org} information technology acceptable use policy", "doc"),
    ]
    search_hits = {"people": set(), "doc": set()}
    search_off = False
    for q, kind in searches:
        try:
            for r in web_search(q, max_results=5, include_domains=scope_domains(scope)):
                if in_scope(r["url"], scope) and is_crawlable(r["url"]):
                    search_hits[kind].add(r["url"])
        except SearchUnavailable as e:  # bad key / plan used up: one error, not one per query
            if not e.repeat:
                errors.append(str(e))
            search_off = True
            break
        except SearchError as e:
            errors.append(str(e))
    log.append(f"Scoped search hits: {len(search_hits['people'])} people pages, {len(search_hits['doc'])} documents"
               + (" (web search unavailable: see errors; pages come from links and sitemaps only)." if search_off
                  else "."))

    max_pages = state.get("max_pages") or SETTINGS.max_pages
    people_budget = max(1, math.ceil(max_pages * 0.6))
    doc_budget = max(1, max_pages - people_budget)

    folders = profile_folders(list(found) + list(search_hits["people"]))
    people_scored = [(people_page_score(u, folders), u) for u in found]
    people_scored += [(people_page_score(u, folders) + 8, u) for u in search_hits["people"]]
    if folders:
        log.append(f"Profile folders (left to enrichment, not LLM): {', '.join(sorted(folders))[:200]}")
    doc_scored = [(score_url(u, DOC_KEYWORDS), u) for u in found]
    doc_scored += [(score_url(u, DOC_KEYWORDS) + 8, u) for u in search_hits["doc"]]

    doc_ranked = pick_diverse(doc_scored, doc_budget * 2)
    doc_urls, doc_backup = doc_ranked[:doc_budget], doc_ranked[doc_budget:]
    people_ranked = [u for u in pick_diverse(people_scored, people_budget * 2 + len(doc_ranked)) if u not in doc_ranked]
    people_urls, people_backup = people_ranked[:people_budget], people_ranked[people_budget:people_budget * 2]
    log.append(f"Selected {len(people_urls)} people pages and {len(doc_urls)} document pages "
               f"from {len(found) + sum(len(v) for v in search_hits.values())} candidate URLs.")
    return {"scope_domain": primary, "crawl_scope": scope, "people_urls": people_urls, "doc_urls": doc_urls,
            "people_backup": people_backup, "doc_backup": doc_backup, "errors": errors, "log": log}


def _budgeted(primary: list[str], backup: list[str]):
    """Yield URLs until len(primary) of them were actually *used*.

    The caller sends back True when a page reached the LLM. Pages that were skipped (fetch
    error, robots, not HTML, duplicate after redirect) are replaced from `backup`, so a dead
    link no longer costs a slot of the page budget.
    """
    budget, used = len(primary), 0
    for url in primary + backup:
        if used >= budget:
            return
        if (yield url):
            used += 1


EXTRACT_PROMPT = """You are extracting OSINT for an authorized penetration test of {org}.
From the web page below, list:
  1. employees: REAL named individuals who work for {org} (staff, faculty, executives, board).
     Use the person's full name, never a job title as the name. Skip students, alumni, news subjects and
     guest speakers unless they are clearly employees. Copy emails and phone numbers exactly as written.
     Set affiliation: "employee" for staff/faculty/executives of {org}; "affiliate" for trustees, board,
     advisory council, emeritus or adjunct roles; "external" if their title names a different employer
     (e.g. "Analyst, Caterpillar"); "student" for students, student workers, graduate assistants and
     alumni (they are out of scope and will be discarded, so label them rather than guess).
  2. role_contacts: shared/role mailboxes or phone lines (help desk, HR, dean's office, admissions...).
Do NOT invent anything. If a field is not on the page, leave it null. If there are no people, return empty lists.

{note}

Page URL: {url}
{text}"""


RECALL_HINT = """

Your first pass missed most of the people on this page. The page uses about {n} person names as card
headings; these were not in your answer:
{names}
List EVERY real person from the page, including advisory boards, trustees and affiliates (set affiliation
accordingly). Skip headings that are not people. Copy contact details only as written on the page."""


def _merge_extraction(result: PageExtraction, more: PageExtraction) -> None:
    """Add people and role contacts from another window of the same page, skipping repeats."""
    known = {analysis.person_key(e.name) for e in result.employees}
    result.employees += [e for e in more.employees if analysis.person_key(e.name) not in known]
    roles = {(r.label, r.email, r.phone) for r in result.role_contacts}
    result.role_contacts += [r for r in more.role_contacts if (r.label, r.email, r.phone) not in roles]


def _extract_page(org: str, page, texts: str | list[str], scope: str | None = None
                  ) -> tuple[PageExtraction | None, str, list[str]]:
    """LLM extraction for one page (one call per text window) plus the recall retry:
    (result, recall note, errors). Thread-safe."""
    texts = [texts] if isinstance(texts, str) else texts
    errors: list[str] = []
    result: PageExtraction | None = None
    for i, window in enumerate(texts):
        try:
            part: PageExtraction = invoke_structured(PageExtraction, EXTRACT_PROMPT.format(
                org=org, url=page.url, text=fence(window), note=UNTRUSTED_NOTE))
        except LLMDisabled:
            continue
        except Exception as e:
            errors.append(f"LLM extraction failed on {page.url}" + (f" (part {i + 1}/{len(texts)})" if len(texts) > 1
                                                                     else "") + f": {e}")
            continue
        if result is None:
            result = part
        else:
            _merge_extraction(result, part)
    if result is None:
        # every model failed (typically free-tier quotas): read the page's own cards instead of losing it
        fallback = heuristic.page_extraction(page.html, scope=scope, text=page.text)
        if fallback is None:
            return None, "", errors
        why = "no-LLM mode" if llm_mod.NO_LLM else "LLM unavailable"
        n = len(fallback.employees)
        return fallback, f"{page.url}: {why}, {n} {'person' if n == 1 else 'people'} read from the page's " \
                         f"name cards (no LLM)", errors
    # Recall check: the same page has yielded 33 people on one run and 4 on another, so compare
    # with the names the page itself uses as card headings and retry once if most were dropped.
    note = ""
    expected = analysis.name_headings(page.html)
    missing = analysis.missed_names(expected, [e.name for e in result.employees])
    if len(missing) >= 5 and len(missing) > len(expected) / 2:
        # First read the skipped people from the page's own cards (no LLM call). Only when the cards
        # cover too few of them is the LLM asked again.
        added, covered = heuristic.fill_from_cards([e.model_dump() for e in result.employees], page.html, missing)
        if added:
            from .models import Employee

            result.employees += [Employee(**p) for p in added]
        if covered >= 0.8 * len(missing):
            return result, (f"{page.url}: {len(expected)} name headings, LLM pass {len(expected) - len(missing)}, "
                            f"{covered} more read from the page's cards (no extra LLM call)"), errors
        missing = analysis.missed_names(expected, [e.name for e in result.employees])
        # re-ask on the window that holds most of the missing names
        text = max(texts, key=lambda t: sum(1 for n in missing if n in t))
        try:
            retry: PageExtraction = invoke_structured(PageExtraction, EXTRACT_PROMPT.format(
                org=org, url=page.url, text=fence(text), note=UNTRUSTED_NOTE) + RECALL_HINT.format(
                n=len(expected), names=fence("\n".join(missing[:60]), "name_list")))
            known = {analysis.person_key(e.name) for e in result.employees}
            extra = [e for e in retry.employees if analysis.person_key(e.name) not in known]
            result.employees += extra
            note = (f"{page.url}: {len(expected)} name headings, first pass "
                    f"{len(expected) - len(missing)}, retry added {len(extra)}")
        except Exception as e:
            errors.append(f"Recall retry failed on {page.url}: {e}")
    return result, note, errors


def extract_people(state: ReconState) -> dict:
    org, scope = state["target"]["name"], state.get("crawl_scope") or state["scope_domain"]
    fetcher = _fetcher(scope)
    employees, roles, visited, errors, corpus, org_socials = {}, [], [], [], [], []
    dropped = misattributed = students = 0
    injections: list[dict] = []
    recall_retries: list[str] = []
    split_pages: list[str] = []
    card_fallbacks: list[str] = []
    seen: set[str] = set()
    urls = _budgeted(state.get("people_urls", []), state.get("people_backup", []))
    used = None
    # Crawl sequentially (politeness), but run the LLM calls for already-fetched pages in parallel:
    # each Groq model has its own token budget, so concurrent calls spill over to the fallback model
    # instead of queueing behind the primary one.
    jobs: list[tuple[Any, Any, dict]] = []  # (page, future, crawl-log entry filled in later)
    pool = ThreadPoolExecutor(max_workers=LLM_WORKERS, thread_name_prefix="extract")
    while True:
        try:
            url = urls.send(used)
        except StopIteration:
            break
        used = False
        try:
            page = fetcher.fetch_page(url)
        except (FetchError, OutOfScopeError) as e:
            errors.append(str(e))
            visited.append({"url": url, "purpose": "people", "status": "error", "found": 0})
            continue
        if page.content_type != "html" or len(page.text) < 50:
            why = "not HTML" if page.content_type != "html" else "almost no text"
            visited.append({"url": url, "purpose": "people", "status": f"skipped ({why})", "found": 0})
            continue
        if page.url.rstrip("/").lower() in seen:
            visited.append({"url": url, "purpose": "people", "status": "skipped (duplicate)", "found": 0})
            continue
        seen.add(page.url.rstrip("/").lower())
        used = True
        injections += [{"url": page.url, "snippet": s} for s in scan(page.text)]
        corpus.append({"url": page.url, "title": page.url, "kind": "page", "text": page.text})
        # people-dense parts first; a big directory is split into several windows instead of cut short
        texts = people_windows(page.text, SETTINGS.max_page_chars, SETTINGS.max_page_windows)
        if len(texts) > 1:
            split_pages.append(f"{page.url} ({len(texts)} parts)")
        slot = {"url": page.url, "purpose": "people", "status": "ok", "found": 0}
        visited.append(slot)  # keeps the crawl log in crawl order
        jobs.append((page, pool.submit(_extract_page, org, page, texts, scope), slot))
    pool.shutdown(wait=True)
    for page, future, slot in jobs:  # results in crawl order, so runs stay reproducible
        result, note, errs = future.result()
        errors += errs
        if note.endswith("(no LLM)"):
            card_fallbacks.append(note)
        elif note:
            recall_retries.append(note)
        if result is None:  # nothing read: the LLM failed, or (no-LLM mode) the page has no name cards
            slot["status"] = "llm error" if errs else "no people found"
            continue
        url = page.url
        try:
            media, page_org_socials = associate_media(page.html, page.url, [e.name for e in result.employees])
        except Exception as e:  # media is enrichment only - never lose the people because of it
            media, page_org_socials = {}, []
            errors.append(f"Photo/social matching failed on {url}: {e}")
        for s in page_org_socials:
            if s["url"] not in {o["url"] for o in org_socials}:
                org_socials.append({**s, "source_url": page.url})
        page_names = [e.name for e in result.employees]  # students too: they still own their contacts
        sections: dict[str, str | None] | None = None  # card reader's section heading per person, if needed
        for emp in result.employees:
            if emp.affiliation == "student" or analysis.is_student(emp.title, emp.department):
                students += 1  # not employees of the client, so out of scope: never stored
                continue
            email, phone = analysis.verify_contact(emp.email, emp.phone, page.text)
            dropped += int(bool(emp.email and not email)) + int(bool(emp.phone and not phone))
            owned_email, owned_phone = analysis.attribute_contacts(emp.name, email, phone, page.text, page_names)
            misattributed += int(bool(email and not owned_email)) + int(bool(phone and not owned_phone))
            email, phone = owned_email, owned_phone
            m = media.get(emp.name, {})
            dept = emp.department
            # a model sometimes copies the title into department, or leaves it out: use the page's own heading
            if not dept or (emp.title and dept.strip().casefold() == emp.title.strip().casefold()):
                if sections is None:
                    sections = _card_sections(page.html)
                dept = sections.get(analysis.person_key(emp.name))
            rec = EmployeeRecord(**{**emp.model_dump(), "department": dept, "email": email, "phone": phone,
                                    "source_url": page.url,
                                    "photo_url": m.get("photo_url"), "social_links": m.get("social_links", []),
                                    "profile_url": m.get("profile_url")})
            key = analysis.person_key(rec.name)  # 'Dr. Jane Q. Doe' and 'Jane Doe' are one person
            if key in employees:  # merge: keep the first non-empty value of each field
                old = employees[key]
                update = {k: v for k, v in rec.model_dump().items() if v and not getattr(old, k)}
                update["social_links"] = list(dict.fromkeys(old.social_links + rec.social_links))
                employees[key] = old.model_copy(update=update)
            else:
                employees[key] = rec
        for rc in result.role_contacts:
            email, phone = analysis.verify_contact(rc.email, rc.phone, page.text)
            if not (email or phone):
                continue
            same = next((r for r in roles if email and (r.get("email") or "").lower() == email.lower()), None)
            if same:  # president@ listed on two pages is one mailbox: keep the first, fill its gaps
                same["phone"] = same.get("phone") or phone
                continue
            roles.append(RoleContactRecord(label=rc.label, email=email, phone=phone, source_url=page.url).model_dump())
        slot["found"] = len(result.employees)
    log = [f"People extraction: {len(employees)} unique individuals, {len(roles)} role contacts "
           f"from {len(visited)} pages; {sum(1 for e in employees.values() if e.photo_url)} photos, "
           f"{sum(1 for e in employees.values() if e.social_links)} with social profiles, "
           f"{len(org_socials)} organization social accounts."]
    if students:
        log.append(f"Scope filter discarded {students} student(s)/alumni: not employees of the client.")
    if dropped:
        log.append(f"Hallucination guard removed {dropped} email/phone value(s) not present on the source page.")
    if misattributed:
        log.append(f"Attribution check removed {misattributed} email/phone value(s) the page lists under a different person.")
    if recall_retries:
        log.append("Recall check re-asked the LLM on " + "; ".join(recall_retries))
    if split_pages:
        log.append("Long pages read in parts: " + "; ".join(split_pages))
    if card_fallbacks:
        log.append("No-LLM fallback: " + "; ".join(card_fallbacks))
    if injections:
        log.append(f"Prompt-injection guard: {len(injections)} instruction-like passage(s) found on target pages "
                   "(fenced as data; reported as a finding).")
    return {"employees": [e.model_dump() for e in employees.values()], "role_contacts": roles,
            "org_socials": org_socials, "injection_hits": injections,
            "pages_visited": visited, "errors": errors, "log": log, "corpus": corpus}


def _profile_priority(e: dict) -> tuple:
    """Visit order for profile pages: employees, then high-value roles (IT, finance, HR, executives),
    then the people missing the most (email counts double), so the page cap goes where it matters."""
    missing = 2 * (not e.get("email")) + (not e.get("phone")) + (not e.get("photo_url")) + (not e.get("title"))
    return (e.get("affiliation", "employee") != "employee",
            analysis.target_category(e.get("title"), e.get("department")) is None, -missing)


def _card_sections(html: str) -> dict[str, str | None]:
    """person_key -> the section heading above that person's card on the page."""
    try:
        return {analysis.person_key(p["name"]): p["department"] for p in heuristic.people_from_cards(html)}
    except Exception:
        return {}


def enrich_profiles(state: ReconState) -> dict:
    """Follow each person's in-scope profile link and fill missing email/phone/photo/title (no LLM)."""
    scope = state.get("crawl_scope") or state["scope_domain"]
    fetcher = _fetcher(scope)
    visited_urls = {p["url"].rstrip("/") for p in state.get("pages_visited", [])}
    todo = [e for e in state.get("employees", [])
            if e.get("profile_url") and e["profile_url"].rstrip("/") not in visited_urls
            and not all(e.get(k) for k in ("email", "phone", "photo_url", "title"))]
    todo.sort(key=_profile_priority)
    todo = todo[: SETTINGS.max_profiles]
    updates, visited, errors, corpus = [], [], [], []
    gained = {"email": 0, "phone": 0, "photo_url": 0, "title": 0}
    for emp in todo:
        url = emp["profile_url"]
        try:
            page = fetcher.fetch_page(url)
        except (FetchError, OutOfScopeError) as e:
            errors.append(str(e))
            visited.append({"url": url, "purpose": "profile", "status": "error", "found": 0})
            continue
        if page.content_type != "html":
            continue
        corpus.append({"url": page.url, "title": f"Profile: {emp['name']}", "kind": "page", "text": page.text})
        email, phone = extract_profile_contacts(page.text, emp["name"], scope)
        try:
            media, _ = associate_media(page.html, page.url, [emp["name"]])
            photo = media.get(emp["name"], {}).get("photo_url")
            socials = media.get(emp["name"], {}).get("social_links", [])
        except Exception:
            photo, socials = None, []
        title = None if emp.get("title") else heuristic.profile_title(page.html, emp["name"])
        upd = {"name": emp["name"], "email": email, "phone": phone, "photo_url": photo, "social_links": socials,
               "title": title}
        new = [k for k in gained if upd.get(k) and not emp.get(k)]
        for k in new:
            gained[k] += 1
        if new:
            upd["enriched_from"] = page.url
        updates.append(upd)
        visited.append({"url": page.url, "purpose": "profile", "status": "ok", "found": len(new)})
    log = [f"Profile enrichment: visited {len(visited)} profile pages; gained {gained['email']} emails, "
           f"{gained['phone']} phones, {gained['photo_url']} photos, {gained['title']} job titles."]
    return {"employees": updates, "pages_visited": visited, "errors": errors, "corpus": corpus, "log": log}


def identity_lookup(state: ReconState) -> dict:
    """ORCID iDs and Gravatar profiles for staff already found on the site (tools/identities.py)."""
    if not (identities.ORCID_ON or identities.GRAVATAR_ON):
        return {"log": ["Identity lookups disabled (OSINT_ORCID=0, OSINT_GRAVATAR=0)."]}
    scope = state.get("crawl_scope") or state["scope_domain"]
    updates, log, errors = identities.lookup(state.get("employees", []), state["target"]["name"], scope)
    return {"employees": updates, "errors": errors, "log": log or ["Identity lookups: no staff to check."]}


def save_photos(state: ReconState) -> dict:
    """Local copies of people's photos (osint/photos.py), so the report never loads them from the site."""
    if photos.PHOTO_DOWNLOADS <= 0:
        return {"log": ["Photo copies disabled (OSINT_PHOTO_DOWNLOADS=0)."]}
    scope = state.get("crawl_scope") or state["scope_domain"]
    updates, log, errors = photos.download_photos(
        [e for e in state.get("employees", []) if e.get("affiliation", "employee") == "employee"],
        _fetcher(scope), lambda url: in_scope(url, scope), order_key=lambda e: -person_exposure(e)[0])
    return {"employees": updates, "log": log, "errors": errors}


DOC_PROMPT = """You are reviewing a document published by {org} as part of an authorized penetration test /
OSINT assessment. Summarize it and list concrete facts that an attacker could use (help-desk procedures,
password/MFA rules, physical access and badges, VPN/remote access, software and vendors in use, approval
chains, who to contact for what). Rate sensitivity: high if it reveals internal procedures or security
controls, medium if it reveals org structure/processes, low if it is generic public information.
If the text is not really a handbook/policy document, set doc_type to "other".

{note}

Source: {url}
{text}"""


def analyze_documents(state: ReconState) -> dict:
    org, scope = state["target"]["name"], state.get("crawl_scope") or state["scope_domain"]
    fetcher = _fetcher(scope)
    docs, visited, errors, corpus, injections = [], [], [], [], []
    seen: set[str] = set()
    urls = _budgeted(state.get("doc_urls", []), state.get("doc_backup", []))
    used = None
    jobs: list[tuple[Any, Any, Any, Any, dict, str]] = []  # (page, pages_read, metadata, future, log, text)
    keyword_fallbacks = 0
    pool = ThreadPoolExecutor(max_workers=LLM_WORKERS, thread_name_prefix="docs")
    while True:
        try:
            url = urls.send(used)
        except StopIteration:
            break
        used = False
        try:
            page = fetcher.fetch_page(url)
            pages_read, meta = None, {}
            if page.content_type == "pdf":
                meta = pdf_metadata(page.raw)
                # read more pages for the RAG index than we send to the LLM summarizer
                text, pages_read = pdf_to_text(page.raw, SETTINGS.rag_pdf_pages)
            elif page.content_type in ("docx", "xlsx", "pptx"):
                meta = office_metadata(page.raw)
                text, pages_read = office_to_text(page.raw, page.content_type)
            else:
                text = page.text
        except (FetchError, OutOfScopeError, OfficeError) as e:
            errors.append(str(e))
            visited.append({"url": url, "purpose": "document", "status": "error", "found": 0})
            continue
        if len(text) < 200:
            visited.append({"url": url, "purpose": "document", "status": "skipped (no text)", "found": 0})
            continue
        if page.url.rstrip("/").lower() in seen:
            visited.append({"url": url, "purpose": "document", "status": "skipped (duplicate)", "found": 0})
            continue
        seen.add(page.url.rstrip("/").lower())
        used = True
        injections += [{"url": page.url, "snippet": s} for s in scan(text)]
        corpus.append({"url": page.url, "title": page.url, "kind": "document", "text": text})
        focused = focus_document_text(text, SETTINGS.max_page_chars)  # skip cover pages and TOCs
        prompt = DOC_PROMPT.format(org=org, url=page.url, text=fence(focused, "document"), note=UNTRUSTED_NOTE)
        slot = {"url": page.url, "purpose": "document", "status": "ok", "found": 1}
        visited.append(slot)
        jobs.append((page, pages_read, meta, pool.submit(invoke_structured, DocumentAnalysis, prompt), slot, text))
    pool.shutdown(wait=True)
    for page, pages_read, meta, future, slot, text in jobs:
        try:
            result: DocumentAnalysis = future.result()
        except Exception as e:
            # every model failed (typically quotas): keep the document with a keyword reading instead
            if not isinstance(e, LLMDisabled):
                errors.append(f"LLM document analysis failed on {page.url}: {e}")
            result = heuristic.document_analysis(text, page.url, meta, page.html)
            slot["status"] = "ok (keyword fallback, no LLM)"
            keyword_fallbacks += 1
        docs.append(DocumentRecord(**result.model_dump(), url=page.url, file_type=page.content_type,
                                   pages_read=pages_read, metadata=meta).model_dump())
    relevant = [d for d in docs if d["doc_type"] != "other"]
    for d in docs:  # give indexed documents their real titles
        for c in corpus:
            if c["url"] == d["url"]:
                c["title"] = d["title"]
    return {"documents": docs, "pages_visited": visited, "errors": errors, "corpus": corpus,
            "injection_hits": injections,
            "log": [f"Document analysis: {len(docs)} analyzed, {len(relevant)} handbooks/policies identified."
                    + (f" {keyword_fallbacks} read by keywords (no LLM)." if keyword_fallbacks
                       else "")]}


def summarize(state: ReconState) -> dict:
    employees = state.get("employees", [])
    pairs = [(e["name"], e["email"]) for e in employees if e.get("email")]
    fmt = analysis.infer_email_format(pairs)
    inferred = analysis.infer_missing_emails(employees, fmt)
    docs = state.get("documents", [])
    depts = sorted({e["department"] for e in employees if e.get("department")})[:25]
    baseline = analysis.baseline_findings({**state, "email_format": fmt})
    prompt = (
        f"Write the executive summary of an authorized OSINT reconnaissance of {state['target']['name']} "
        f"({state['target']['website']}). Be factual and concise; this goes to the client.\n\n"
        f"Named individuals found: {len(employees)} "
        f"({sum(1 for e in employees if e.get('affiliation', 'employee') == 'employee')} employees, rest affiliates/external; "
        f"{sum(1 for e in employees if e.get('email'))} with email, "
        f"{sum(1 for e in employees if e.get('phone'))} with phone)\n"
        f"Departments seen: {', '.join(depts) or 'n/a'}\n"
        f"Role mailboxes: {', '.join(sorted({r['email'] for r in state.get('role_contacts', []) if r.get('email')})[:15]) or 'n/a'}\n"
        f"Email format analysis: {fmt}\n"
        f"Email security (DNS): {_email_sec_brief(state.get('email_security') or {})}\n"
        f"Documents: " + "; ".join(
            f"{d['title']} [{d['doc_type']}, sensitivity {d['sensitivity']}]: {' | '.join(d['security_relevant_items'][:4])}"
            for d in docs[:10]) +
        "\n\nAutomated checks already reported these findings (do NOT repeat them):\n" +
        "\n".join(f"- [{f['severity']}] {f['title']}" for f in baseline) +
        "\n\nAdd 2-6 further findings an external social-engineering attacker could exploit, mainly from the "
        "documents and people data (e.g. help-desk or password-reset procedures, org-chart and approval chains, "
        "vendors). Every finding needs concrete evidence quoted from the data above and a specific "
        "recommendation. Only claim what the data explicitly states - if a procedure (e.g. password reset) is "
        "not described above, do not say it is exposed. Fewer, well-supported findings are better. "
        "Set email_format to a short human description of the inferred pattern, or null if unknown. "
        "Set suggested_questions to 4-6 short, specific questions an assessor could ask a Q&A assistant over "
        "these documents and people (e.g. 'How does the help desk verify a caller before a password reset?')."
    )
    errors: list[str] = []
    try:
        summary = invoke_structured(ReconSummary, prompt).model_dump()
        log = ["Executive summary written."]
    except Exception as e:
        # no model available: a factual summary from the same data, and every later step still runs
        summary = ReconSummary(executive_summary=fallback_summary(state, baseline, fmt),
                               email_format=fmt.get("description")).model_dump()
        if not isinstance(e, LLMDisabled):
            errors.append(f"Summary LLM failed: {e}")
        log = ["Summary LLM unavailable: wrote a factual summary from the collected data instead."]
    summary["findings"] = _rank(baseline + summary.get("findings", []))
    if fmt.get("description"):  # prefer the deterministic answer over the LLM's guess
        summary["email_format"] = f"{fmt['description']} - {fmt['matches']}/{fmt['tested']} verified addresses"
    if inferred:
        log.append(f"Inferred {len(inferred)} likely email addresses from the {fmt['pattern']} pattern "
                   f"(confidence {fmt['confidence']:.0%}); kept in a separate column.")
    chart = infer_org_chart(state.get("employees", []))
    reports = direct_reports(chart)
    org_updates = [{"name": r["name"], "manager": r["manager"], "direct_reports": reports.get(r["name"], [])}
                   for r in chart if r["manager"] or r["name"] in reports]
    linked = sum(1 for r in chart if r["manager"])
    if linked:
        log.append(f"Org chart: inferred a reporting line for {linked} of {len(chart)} employees.")
    pretexts = pretext_risks({**state, "email_format": fmt})
    if pretexts:
        log.append("Pretext risks: " + ", ".join(f"{p['group']} ({p['likelihood']})" for p in pretexts))
    return {"email_format": fmt, "summary": summary, "employees": inferred + org_updates, "log": log,
            "pretexts": pretexts, "org_chart": chart, "errors": errors}


def fallback_summary(state: dict, findings: list[dict], fmt: dict) -> str:
    """Executive summary written from the collected data when no LLM is available (facts only)."""
    org = (state.get("target") or {}).get("name") or state.get("scope_domain") or "The organization"
    people = [e for e in state.get("employees", []) if e.get("affiliation", "employee") == "employee"]
    emails = sum(1 for e in people if e.get("email"))
    phones = sum(1 for e in people if e.get("phone"))
    hv = analysis.high_value_targets(people)
    docs = state.get("documents", [])
    sensitive = [d for d in docs if d.get("sensitivity") in ("high", "medium")]
    top = [f for f in _rank(findings) if f.get("severity") in ("critical", "high")][:3]
    parts = [f"{org}'s public website lists {len(people)} employees, {emails} of them with a direct email "
             f"address and {phones} with a phone number."]
    if hv:
        parts.append("High-value roles for social engineering are publicly identifiable: "
                     + ", ".join(f"{cat} ({len(v)})" for cat, v in sorted(hv.items(), key=lambda kv: -len(kv[1])))
                     + ".")
    if fmt.get("description"):
        parts.append(f"Email addresses follow a predictable pattern ({fmt['description']}), so addresses can be "
                     f"guessed for staff who are not listed.")
    sec = state.get("email_security") or {}
    if sec.get("spoofability"):
        parts.append(f"Email spoofing risk for the domain is rated {sec['spoofability']}.")
    if docs:
        parts.append(f"{len(docs)} public documents were reviewed, {len(sensitive)} with medium or high "
                     f"sensitivity.")
    if top:
        parts.append("Most serious findings: " + "; ".join(f["title"] for f in top) + ".")
    parts.append("(Written automatically from the collected data because no language model was available; "
                 "see the findings for evidence and recommendations.)")
    return " ".join(parts)


_TITLE_STOP = {"the", "a", "an", "of", "and", "or", "for", "to", "in", "on", "as", "is", "are", "by", "with",
               "may", "can", "enable", "enables", "allow", "allows", "facilitate", "facilitates", "potential",
               "publicly", "public", "exposes", "exposed", "reveals", "staff", "internal"}


def _title_words(title: str) -> set[str]:
    words = {w.rstrip("s") for w in re.findall(r"[a-z]+", title.lower())}
    return {w for w in words if w not in _TITLE_STOP and len(w) > 2}


def _rank(findings: list[dict]) -> list[dict]:
    """Drop near-duplicate findings (automated checks win), then order by severity.

    Two titles are duplicates when their content words overlap by >= 60% of the shorter title,
    e.g. 'Predictable email format facilitates credential harvesting' ~ 'Predictable email address format'.
    """
    kept: list[dict] = []
    for f in sorted(findings, key=lambda f: f.get("source") != "automated check"):  # automated first
        words = _title_words(f["title"])
        dup = any(words and (k := _title_words(g["title"])) and
                  len(words & k) / min(len(words), len(k)) >= 0.6 for g in kept)
        if not dup:
            kept.append(f)
    return attack.annotate(sorted(kept, key=lambda f: SEVERITY_ORDER.get(f.get("severity"), 9)))


def build_index(state: ReconState) -> dict:
    """RAG: chunk + embed every collected page/document into a persisted Chroma index for Q&A."""
    corpus = state.get("corpus", [])
    if not corpus:
        return {"log": ["RAG index skipped: no text collected."]}
    name = f"{(state.get('scope_domain') or 'target').replace('.', '_')}_{datetime.now():%Y%m%d_%H%M%S}"
    meta = {"target": state.get("target", {}), "address": state.get("address"),
            "employees": state.get("employees", []), "role_contacts": state.get("role_contacts", []),
            "documents": [{"title": d["title"], "url": d["url"]} for d in state.get("documents", [])],
            "suggested_questions": clean_questions((state.get("summary") or {}).get("suggested_questions"))
            or suggest_questions(state.get("documents", []), state.get("employees", []))}
    try:
        path, chunks = rag_build_index(corpus, name, meta)
    except Exception as e:  # RagError, embeddings model download / disk errors must not kill the report
        return {"errors": [f"RAG indexing failed: {e}"], "log": ["RAG index could not be built."]}
    return {"index_path": str(path), "index_chunks": chunks,
            "log": [f"RAG index built: {chunks} chunks from {len(corpus)} sources -> {path}"]}


def _email_sec_brief(sec: dict) -> str:
    if not sec:
        return "not available"
    return (f"provider {sec['provider']}, SPF {sec['spf']['all']}, DMARC {sec['dmarc']['policy']}, "
            f"spoofability {sec['spoofability']} ({' '.join(sec['reasons'])}); "
            f"third-party senders: {', '.join(sec['senders'][:8]) or 'none'}")


def export(state: ReconState) -> dict:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = re.sub(r"[^A-Za-z0-9-]+", "_", state.get("scope_domain") or "target").strip("_") or "target"
    path = SETTINGS.output_dir / f"osint_{name}_{stamp}.xlsx"
    changes, change_log = {}, []
    audit_summary = AUDIT.summary(state.get("crawl_scope") or state.get("scope_domain"))
    try:  # compare with the previous saved run of the same domain
        prev = previous_run(SETTINGS.output_dir, state.get("scope_domain", ""))
        if prev:
            changes = diff_runs(prev, {**state, "saved_at": stamp})
            change_log = [describe_changes(changes)]
    except Exception as e:  # history is a bonus; never block the report
        change_log = [f"Run comparison skipped: {e}"]
    try:
        write_report({**state, "llm_usage": USAGE.describe(), "changes": changes,
                      "audit": AUDIT.entries(), "audit_summary": audit_summary}, path)
    except Exception as e:
        return {"errors": [f"Excel export failed: {e}"], "log": ["Excel export failed."]}
    redacted_path = path.with_name(path.stem + "_redacted.xlsx")
    try:  # shareable copy: names, roles and findings, with contact details masked
        write_report(redact_state({**state, "llm_usage": USAGE.describe(), "changes": changes,
                                   "audit_summary": audit_summary}), redacted_path)
    except Exception as e:
        redacted_path = None
        change_log.append(f"Redacted copy not written: {e}")
    docx_path = path.with_suffix(".docx")
    try:  # executive report for management: findings and figures, no individual contact details
        write_docx({**state, "audit_summary": audit_summary}, docx_path)
    except Exception as e:
        docx_path = None
        change_log.append(f"Executive report (.docx) not written: {e}")
    purged = purge_old_runs(SETTINGS.output_dir, SETTINGS.retention_days)
    if purged:
        change_log.append(f"Retention: deleted {len(purged)} item(s) older than {SETTINGS.retention_days:g} days.")
    result = {"report_path": str(path), "llm_usage": USAGE.describe(), "changes": changes,
              "redacted_report_path": str(redacted_path) if redacted_path else None,
              "docx_report_path": str(docx_path) if docx_path else None,
              "audit": AUDIT.entries(), "audit_summary": audit_summary}
    try:  # full results as JSON so a run can be replayed in the UI without any API calls
        save_run({**state, **result}, path.with_suffix(".json"))
    except Exception as e:
        return {**result, "errors": [f"Could not save run JSON: {e}"],
                "log": [USAGE.describe(), f"Report written to {path}"]}
    return {**result, "log": [USAGE.describe(), describe_audit(audit_summary), *change_log,
                              "Time per step: " + describe_timings(state.get("timings") or []),
                              f"Report written to {path} (+ .json for replay)"]}


def fail(state: ReconState) -> dict:
    return {"status": "failed", "log": ["Run stopped - see errors."]}


# --------------------------------------------------------------------------- routing

def route_after_validate(state: ReconState) -> str:
    return "fail" if state.get("status") == "failed" else "geocode"


def route_after_geocode(state: ReconState) -> str:
    if state.get("status") == "failed":
        return "fail"
    if state.get("target", {}).get("website"):
        return "infra_recon"
    if not state.get("address") and not state.get("company_name"):
        return "fail"  # nothing to search for (a website-only run always has a target by now)
    return "resolve_target"


def route_after_resolve(state: ReconState) -> str:
    return "infra_recon" if state.get("target", {}).get("website") else "fail"


def route_after_discover(state: ReconState) -> list[str] | str:
    if not state.get("people_urls") and not state.get("doc_urls"):
        return "summarize"
    return ["extract_people", "analyze_documents"]  # parallel fan-out


# --------------------------------------------------------------------------- build

def _timed(name: str, fn):
    """Wrap a node so its wall-clock duration is added to state['timings']."""
    import functools

    @functools.wraps(fn)
    def run(state):
        t0 = time.perf_counter()
        out = fn(state) or {}
        return {**out, "timings": [{"node": name, "seconds": round(time.perf_counter() - t0, 2)}]}
    return run


def describe_timings(timings: list[dict]) -> str:
    """'discover 41.0s, extract_people 230.5s, ...' slowest first."""
    return ", ".join(f"{t['node']} {t['seconds']:.1f}s" for t in sorted(timings, key=lambda t: -t["seconds"]))


def build_graph():
    g = StateGraph(ReconState)
    for name, fn in [("validate_input", validate_input), ("geocode", geocode), ("resolve_target", resolve_target),
                     ("infra_recon", infra_recon), ("archive_recon", archive_recon), ("discover", discover), ("extract_people", extract_people),
                     ("enrich_profiles", enrich_profiles), ("identity_lookup", identity_lookup),
                     ("save_photos", save_photos),
                     ("analyze_documents", analyze_documents), ("summarize", summarize),
                     ("build_index", build_index), ("export", export), ("fail", fail)]:
        g.add_node(name, _timed(name, fn))
    g.add_edge(START, "validate_input")
    g.add_conditional_edges("validate_input", route_after_validate, ["geocode", "fail"])
    g.add_conditional_edges("geocode", route_after_geocode, ["infra_recon", "resolve_target", "fail"])
    g.add_conditional_edges("resolve_target", route_after_resolve, ["infra_recon", "fail"])
    g.add_edge("infra_recon", "archive_recon")
    g.add_edge("archive_recon", "discover")
    g.add_conditional_edges("discover", route_after_discover, ["extract_people", "analyze_documents", "summarize"])
    g.add_edge("extract_people", "enrich_profiles")
    g.add_edge("enrich_profiles", "identity_lookup")
    g.add_edge("identity_lookup", "save_photos")
    g.add_edge(["save_photos", "analyze_documents"], "summarize")  # join: waits for both branches
    g.add_edge("summarize", "build_index")
    g.add_edge("build_index", "export")
    g.add_edge("export", END)
    g.add_edge("fail", END)
    return g.compile()


GRAPH = None


def get_graph():
    global GRAPH
    if GRAPH is None:
        GRAPH = build_graph()
    return GRAPH


def run_streaming(state: ReconState, config: dict | None = None, on_update=None) -> dict:
    """Run the graph, calling `on_update(node, delta)` as each node finishes; returns the final state.

    The final state is the graph's own (stream mode "values"), with every reducer applied. Rebuilding it
    from the per-node deltas is wrong: enrichment, identity, photo, inferred-email and org-chart updates are
    partial rows that the `employees` reducer merges by name, so adding them up shows each person several
    times. An unexpected exception is recorded in the returned state instead of escaping (the UI's and the
    CLI's last-resort safety net), keeping everything collected up to that point. A run stopped from the UI
    (osint/cancel.py) ends the same way, with status "cancelled" and no report."""
    final: dict = dict(state)
    try:
        for mode, chunk in get_graph().stream(state, config, stream_mode=["updates", "values"]):
            if mode == "values":
                final = dict(chunk)
            elif on_update:
                for node, delta in chunk.items():
                    on_update(node, delta or {})
    except cancel.RunCancelled:
        final["status"] = "cancelled"
        final["log"] = list(final.get("log") or []) + [
            f"{cancel.MESSAGE} Nothing more was requested from the target or the LLM; no report was written."]
    except Exception as e:
        final["errors"] = list(final.get("errors") or []) + [f"Unexpected error: {type(e).__name__}: {e}"]
        final["status"] = "failed"
    return final


def initial_state(address: str | None = None, company_name: str | None = None, authorized: bool = False,
                  max_pages: int | None = None, website: str | None = None,
                  extra_domains: list[str] | str | None = None) -> ReconState:
    return ReconState(address=address, company_name=company_name, website=website, authorized=authorized,
                      extra_domains=extra_domains or [],
                      max_pages=max_pages or SETTINGS.max_pages,
                      employees=[], role_contacts=[], org_socials=[], documents=[], pages_visited=[], corpus=[], errors=[], log=[],
                      injection_hits=[], timings=[])
