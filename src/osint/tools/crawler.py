"""Tool 3: Scope-enforced, polite web fetcher + page discovery.

Guardrails built in here (these matter in real engagements, not just for grading):
  * Scope: only URLs on the target's registered domain (and its subdomains) are fetched.
  * robots.txt is honored for every host.
  * Global rate limit (one request per SETTINGS.request_delay seconds), even across threads.
  * Hard caps on page count, response size, and timeouts.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from pathlib import Path
import urllib.robotparser
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from ..config import SETTINGS
from ..audit import AUDIT
from .. import cancel
from ..office import office_kind
from .render import RenderError, needs_render, render, render_status

MAX_BYTES = 15 * 1024 * 1024  # 15 MB (handbooks can be large PDFs)
SSRF_GUARD = os.getenv("OSINT_SSRF_GUARD", "1") != "0"  # only fetch hosts that resolve to public IPs

# Second-level public suffixes we handle explicitly (a full Public Suffix List is overkill here).
_TWO_LEVEL_SUFFIXES = {"co.uk", "ac.uk", "gov.uk", "org.uk", "com.au", "edu.au", "co.jp", "com.br", "co.in"}

PEOPLE_KEYWORDS = {
    "directory": 6, "staff": 6, "faculty": 5, "people": 5, "team": 5, "leadership": 6,
    "our-team": 6, "employees": 5, "administration": 4, "about": 2, "contact": 4,
    "board": 3, "executive": 4, "officers": 4, "personnel": 5, "bio": 2, "profile": 2,
}
DOC_KEYWORDS = {
    "handbook": 10, "policy": 5, "policies": 5, "manual": 6, "code-of-conduct": 5, "guidelines": 3,
    "procedures": 4, "acceptable-use": 6, "information-security": 6, "it-policy": 6, "benefits": 3,
    "onboarding": 5, "new-employee": 6, "human-resources": 4, "hr": 2,
}
SKIP_RE = re.compile(r"\.(jpg|jpeg|png|gif|svg|webp|css|js|ico|zip|mp4|mp3|mov|doc|xls|ppt)$|/(wp-json|feed|tag|category)/", re.I)


CACHE_HOURS = float(os.getenv("OSINT_CACHE_HOURS", "24"))   # 0 disables the cache
FAILURE_CACHE_HOURS = 1.0                                    # remember slow/broken URLs briefly
FETCH_RETRIES = max(0, int(os.getenv("OSINT_FETCH_RETRIES", "1")))  # extra tries for transient errors
ROBOTS_RETRIES = max(2, FETCH_RETRIES)  # robots.txt gates the whole site, so it gets more chances
RETRY_STATUS = {429, 502, 503, 504}
MAX_RETRY_WAIT = 30.0
MAX_REDIRECTS = 5  # RFC 9309 asks crawlers to follow at least five for robots.txt; plenty for pages too
CONNECT_TIMEOUT = float(os.getenv("OSINT_CONNECT_TIMEOUT", "10"))  # a host that won't even connect is down


def _retry_after(value: str | None, default: float) -> float:
    """Seconds from a Retry-After header (seconds form only), capped at MAX_RETRY_WAIT."""
    try:
        return min(MAX_RETRY_WAIT, max(0.0, float(value)))
    except (TypeError, ValueError):
        return default


class ResponseCache:
    """Tiny on-disk HTTP cache: re-runs are faster and send far fewer requests to the target."""

    def __init__(self, root: Path, ttl_hours: float):
        self.root, self.ttl = Path(root), ttl_hours * 3600
        self.hits = 0

    def _paths(self, url: str) -> tuple[Path, Path]:
        h = hashlib.sha1(url.encode()).hexdigest()
        d = self.root / h[:2]
        return d / f"{h}.json", d / f"{h}.bin"

    def get(self, url: str) -> tuple[dict, bytes | None] | None:
        if self.ttl <= 0:
            return None
        meta_p, body_p = self._paths(url)
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        ttl = FAILURE_CACHE_HOURS * 3600 if meta.get("error") else self.ttl
        if time.time() - meta.get("ts", 0) > ttl:
            return None
        body = None
        if not meta.get("error"):
            try:
                body = body_p.read_bytes()
            except OSError:
                return None
        self.hits += 1
        return meta, body

    def put(self, url: str, meta: dict, body: bytes | None = None) -> None:
        if self.ttl <= 0:
            return
        meta_p, body_p = self._paths(url)
        try:
            meta_p.parent.mkdir(parents=True, exist_ok=True)
            if body is not None:
                body_p.write_bytes(body)
            meta_p.write_text(json.dumps({**meta, "ts": time.time()}), encoding="utf-8")
        except OSError:
            pass  # caching is best-effort


def _cached_response(meta: dict, body: bytes) -> requests.Response:
    from requests.structures import CaseInsensitiveDict

    r = requests.Response()
    r.status_code, r.url, r._content = 200, meta["url"], body
    r.headers = CaseInsensitiveDict({"Content-Type": meta.get("content_type", "")})
    r.encoding = meta.get("encoding")
    return r


class OutOfScopeError(ValueError):
    pass


class FetchError(RuntimeError):
    pass


def is_bare_host(host: str) -> bool:
    """An IP address or a one-label name ('localhost'): no registered domain to widen to."""
    import ipaddress

    host = (host or "").lower().strip(".").strip("[]")
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return "." not in host


def registered_domain(url_or_host: str) -> str:
    """'https://www.cs.bradley.edu/x' -> 'bradley.edu'; an IP address or 'localhost' is its own scope.

    (The last two labels of 127.0.0.1 are '0.1', which put every address ending in .0.1 in scope and
    sent DNS, certificate and archive look-ups for '0.1' to third parties in a lab run.)"""
    host = urlparse(url_or_host).hostname if "://" in url_or_host else url_or_host
    host = (host or "").lower().strip(".")
    if is_bare_host(host):
        return host.strip("[]")
    parts = host.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in _TWO_LEVEL_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


_INTERNAL_SUFFIXES = (".local", ".localhost", ".internal", ".lan", ".home", ".corp", ".intranet", ".localdomain")


@lru_cache(maxsize=512)
def host_is_public(host: str) -> tuple[bool, str]:
    """(ok, reason): the host is a DNS name that resolves only to globally routable addresses.

    Guards against SSRF: a target website taken from map data or an LLM ('http://127.0.0.1',
    'http://intranet/') or an in-scope subdomain that resolves to a private IP would otherwise be
    fetched from inside the analyst's own network.
    """
    import ipaddress
    import socket

    host = (host or "").lower().strip(".")
    try:
        ipaddress.ip_address(host.strip("[]"))
        return False, f"{host} is an IP address, not a public domain name"
    except ValueError:
        pass
    if "." not in host or host == "localhost" or host.endswith(_INTERNAL_SUFFIXES):
        return False, f"{host} is not a public domain name"
    try:
        addrs = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except (socket.gaierror, UnicodeError, OSError) as e:
        return False, f"{host} does not resolve ({e})"
    private = sorted(a for a in addrs if not ipaddress.ip_address(a.split("%")[0]).is_global)
    if private:
        return False, f"{host} resolves to non-public address(es) {', '.join(private)}"
    return True, ""


def scope_domains(scope: str) -> list[str]:
    """A scope is one registered domain or several, comma-separated: 'bradley.edu,bradleybraves.com'."""
    return [d.strip().lower().strip(".") for d in (scope or "").split(",") if d.strip()]


def scope_label(scope: str) -> str:
    return ", ".join(d if is_bare_host(d) else f"*.{d}" for d in scope_domains(scope))


def in_scope(url: str, scope_domain: str) -> bool:
    try:
        p = urlparse(url)
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    # Userinfo or a backslash in the authority is where URL parsers disagree: Python/requests read
    # 'https://evil.com\@x.edu/' as host x.edu, browsers as evil.com. Never treat those as in scope.
    if "@" in p.netloc or "\\" in url.split("?", 1)[0].split("#", 1)[0] or any(c.isspace() for c in p.netloc):
        return False
    host = p.hostname.lower()
    return any(host == d or host.endswith("." + d) for d in scope_domains(scope_domain))


def normalize_url(url: str, base: str | None = None) -> str:
    if base:
        url = urljoin(base, url)
    url, _ = urldefrag(url)
    return url.strip()


@dataclass
class FetchedPage:
    url: str
    content_type: str  # "html" | "pdf" | "docx" | "xlsx" | "pptx" | "other"
    text: str
    links: list[str]
    raw: bytes = b""
    html: str = ""
    rendered: bool = False  # True when the HTML came from headless Chromium


class ScopedFetcher:
    """Thread-safe, rate-limited HTTP client locked to a single registered domain."""

    def __init__(self, scope_domain: str):
        self.scope_domain = scope_domain
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": SETTINGS.user_agent})
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self.robots_notes: dict[str, str] = {}  # why a site is treated as disallowed
        self._lock = threading.Lock()
        self._last_request = 0.0
        self.requests_made = 0
        self.cache = ResponseCache(SETTINGS.output_dir / "cache", CACHE_HOURS)

    # -- transient failures --
    def _get_retrying(self, url: str, retries: int, **kwargs) -> requests.Response:
        """GET with a few retries for timeouts, dropped connections and 429/502/503/504.

        One slow moment on the target should not cost a page, or (for robots.txt) the whole site.
        Waits 2 s, 4 s, ... or the server's Retry-After (capped), and goes through the rate limiter.
        A host that does not accept the connection within CONNECT_TIMEOUT is not retried: it is down or
        firewalled (dev.bradley.edu cost 90 s of retries in a live run), not slow."""
        t = kwargs.get("timeout")
        if isinstance(t, (int, float)):
            kwargs["timeout"] = (min(CONNECT_TIMEOUT, t), t)
        attempt = 0
        while True:
            self._throttle()
            try:
                r = cancel.run(self.session.get, url, **kwargs)  # given up on at once if the run is stopped
            except cancel.RunCancelled:
                AUDIT.record("target", url, "abandoned", "run stopped while the request was in flight")
                raise
            except (requests.Timeout, requests.ConnectionError) as e:
                if attempt >= retries or isinstance(e, requests.ConnectTimeout):
                    raise
                AUDIT.record("target", url, "retry", type(e).__name__)
                wait = 2.0 * (attempt + 1)
            else:
                if r.status_code not in RETRY_STATUS or attempt >= retries:
                    return r
                AUDIT.record("target", url, "retry", f"HTTP {r.status_code}")
                wait = _retry_after(r.headers.get("Retry-After"), 2.0 * (attempt + 1))
                try:
                    r.close()
                except Exception:
                    pass
            attempt += 1
            cancel.sleep(wait)  # back-off; ends early if the run is stopped

    # -- redirects --
    def _hop_problem(self, url: str) -> tuple[str, str] | None:
        """(audit outcome, reason) when `url` may not be requested at all (scope, non-public host), else None."""
        if not in_scope(url, self.scope_domain):
            return "out of scope", f"scope {scope_label(self.scope_domain)}"
        if SSRF_GUARD:
            ok, why = host_is_public(urlparse(url).hostname or "")
            if not ok:
                return "non-public host", why
        return None

    def _request(self, url: str, retries: int, timeout: float, check_robots: bool,
                 stream: bool = False) -> requests.Response:
        """GET that follows redirects itself, checking every hop BEFORE it is requested.

        With requests' own redirect handling the next location is fetched first and can only be checked
        afterwards: an in-scope page answering '302 Location: http://169.254.169.254/' or
        'https://other-company.com/' would already have sent that request, and the audit log would have
        filed it under the in-scope URL. Here each hop must be in scope, on a public host and (for
        pages) allowed by that host's robots.txt, and each request is logged under its real URL."""
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            r = self._get_retrying(current, retries, timeout=timeout, stream=stream, allow_redirects=False)
            if not r.is_redirect:
                return r
            nxt = normalize_url(r.headers.get("Location", ""), current)
            AUDIT.record("target", current, f"HTTP {r.status_code}", f"redirect to {nxt}")
            try:
                r.close()
            except Exception:
                pass
            problem = self._hop_problem(nxt)
            if problem:
                AUDIT.record("blocked", nxt, f"redirect: {problem[0]}", f"from {current}; {problem[1]}")
                raise OutOfScopeError(f"Redirected out of scope: {url} -> {nxt} ({problem[1]})")
            if check_robots and not self.robots_allows(nxt):
                p = urlparse(nxt)
                note = self.robots_notes.get(f"{p.scheme}://{p.netloc}")
                AUDIT.record("blocked", nxt, "robots.txt", f"redirect from {current}" + (f"; {note}" if note else ""))
                raise FetchError(f"Disallowed by robots.txt: {url} redirects to {nxt}")
            current = nxt
        raise FetchError(f"Too many redirects (more than {MAX_REDIRECTS}): {url}")

    # -- politeness --
    def _throttle(self) -> None:
        cancel.check()  # every request to the target passes here: a stopped run sends no more
        with self._lock:
            wait = self._last_request + SETTINGS.request_delay - time.monotonic()
            if wait > 0:
                cancel.sleep(wait)
            self._last_request = time.monotonic()
            self.requests_made += 1

    def robots_allows(self, url: str) -> bool:
        p = urlparse(url)
        root = f"{p.scheme}://{p.netloc}"
        if root not in self._robots:
            # RFC 9309: 2xx -> obey the rules; 4xx -> no robots.txt, crawl allowed; 5xx or a network
            # error -> robots.txt is *unreachable*, and the crawler MUST assume complete disallow.
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self._request(root + "/robots.txt", ROBOTS_RETRIES, SETTINGS.request_timeout, check_robots=False)
                AUDIT.record("target", r.url or root + "/robots.txt", f"HTTP {r.status_code}", "robots.txt")
                if r.status_code >= 500:
                    rp.disallow_all = True
                    self.robots_notes[root] = f"robots.txt unreachable (HTTP {r.status_code}): site treated as disallowed (RFC 9309)"
                else:
                    rp.parse(r.text.splitlines() if 200 <= r.status_code < 300 else [])
            except requests.RequestException as e:
                AUDIT.record("target", root + "/robots.txt", "error", type(e).__name__)
                rp.disallow_all = True
                self.robots_notes[root] = f"robots.txt unreachable ({type(e).__name__}): site treated as disallowed (RFC 9309)"
            except (OutOfScopeError, FetchError) as e:
                # the rules can't be read without leaving the scope (or the redirects never end): stay out
                rp.disallow_all = True
                self.robots_notes[root] = f"robots.txt not readable within scope ({e}): site treated as disallowed"
            self._robots[root] = rp
        rp = self._robots[root]
        return rp.can_fetch(SETTINGS.user_agent, url) if rp else True

    def sitemaps_from_robots(self, root_url: str) -> list[str]:
        p = urlparse(root_url)
        root = f"{p.scheme}://{p.netloc}"
        self.robots_allows(root + "/")  # populates cache
        rp = self._robots.get(root)
        return list(rp.site_maps() or []) if rp else []

    # -- fetching --
    def get(self, url: str, timeout: float | None = None) -> requests.Response:
        if not in_scope(url, self.scope_domain):
            AUDIT.record("blocked", url, "out of scope", f"scope {scope_label(self.scope_domain)}")
            raise OutOfScopeError(f"Blocked out-of-scope URL: {url} (scope: {scope_label(self.scope_domain)})")
        if SSRF_GUARD:
            ok, why = host_is_public(urlparse(url).hostname or "")
            if not ok:
                AUDIT.record("blocked", url, "non-public host", why)
                raise OutOfScopeError(f"Blocked non-public host: {why}")
        if not self.robots_allows(url):
            p = urlparse(url)
            note = self.robots_notes.get(f"{p.scheme}://{p.netloc}")
            AUDIT.record("blocked", url, "robots.txt", note or "disallowed")
            raise FetchError(f"Disallowed by robots.txt: {url}" + (f" - {note}" if note else ""))
        cached = self.cache.get(url)
        if cached:
            meta, body = cached
            AUDIT.record("target", url, "cache", meta.get("error", ""))
            if meta.get("error"):
                raise FetchError(f"{meta['error']} (cached failure)")
            return _cached_response(meta, body)
        try:
            r = self._request(url, FETCH_RETRIES, timeout or SETTINGS.request_timeout, check_robots=True,
                              stream=True)
            r.raise_for_status()
        except requests.RequestException as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            failed = getattr(getattr(e, "response", None), "url", None) or url
            AUDIT.record("target", failed, f"HTTP {status}" if status else "error", type(e).__name__)
            if isinstance(e, (requests.Timeout, requests.HTTPError)):  # don't retry these again for a while
                self.cache.put(url, {"url": url, "error": f"Failed to fetch {url}: {e}"})
            raise FetchError(f"Failed to fetch {url}: {e}") from e
        r.url = r.url or url
        AUDIT.record("target", r.url, f"HTTP {r.status_code}", f"redirected from {url}" if r.url != url else "")
        if not in_scope(r.url, self.scope_domain):
            AUDIT.record("blocked", r.url, "redirect out of scope", f"from {url}")
            raise OutOfScopeError(f"Redirected out of scope: {url} -> {r.url}")
        size = int(r.headers.get("Content-Length") or 0)
        if size > MAX_BYTES:
            raise FetchError(f"Response too large ({size} bytes): {url}")
        r._content = r.raw.read(MAX_BYTES + 1, decode_content=True)
        if len(r._content) > MAX_BYTES:
            raise FetchError(f"Response too large: {url}")
        self.cache.put(url, {"url": r.url, "content_type": r.headers.get("Content-Type", ""),
                             "encoding": r.encoding}, r._content)
        return r

    def fetch_page(self, url: str) -> FetchedPage:
        r = self.get(url)
        ctype = r.headers.get("Content-Type", "").lower()
        if "pdf" in ctype or url.lower().endswith(".pdf"):
            return FetchedPage(url=r.url, content_type="pdf", text="", links=[], raw=r.content)
        if kind := office_kind(r.url, ctype):
            return FetchedPage(url=r.url, content_type=kind, text="", links=[], raw=r.content)
        if "html" not in ctype and "xml" not in ctype:
            return FetchedPage(url=r.url, content_type="other", text="", links=[])
        html = r.text
        text, links = html_to_text(html, r.url)
        if needs_render(html, text) and render_status()[0]:  # JS-only directory: render, same scope rules
            try:
                html = render(r.url, self.scope_domain, fetcher=self)  # its robots.txt and rate limit apply
                text, links = html_to_text(html, r.url)
                return FetchedPage(url=r.url, content_type="html", text=text, links=links, html=html, rendered=True)
            except RenderError:
                pass  # keep the unrendered page
        return FetchedPage(url=r.url, content_type="html", text=text, links=links, html=html)


def html_to_text(html: str, base_url: str) -> tuple[str, list[str]]:
    """Visible main-content text (plus mailto/tel hints) and all absolute links."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("http", "/", "./", "../")) or not re.match(r"^[a-z]+:", href):
            links.append(normalize_url(href, base_url))
    for tag in soup(["script", "style", "noscript", "svg", "form", "iframe"]):
        tag.decompose()
    main = soup.find("main") or soup.find(id=re.compile("content|main", re.I)) or soup.body or soup
    for tag in main.find_all(["nav", "header", "footer", "aside"]):
        tag.decompose()
    contacts = []
    for a in main.find_all("a", href=True):
        h = a["href"]
        if h.startswith("mailto:"):
            contacts.append(h.split("?")[0])
        elif h.startswith("tel:"):
            contacts.append(h)
    text = re.sub(r"\s+", " ", main.get_text(" ")).strip()
    if contacts:
        text += "\n[links on page: " + ", ".join(dict.fromkeys(contacts)) + "]"
    return text, list(dict.fromkeys(links))


def pdf_to_text(raw: bytes, max_pages: int) -> tuple[str, int]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(raw))
        pages = reader.pages[:max_pages]
        text = "\n".join((p.extract_text() or "") for p in pages)
    except Exception as e:  # malformed / encrypted PDFs
        raise FetchError(f"Could not read PDF: {e}") from e
    return re.sub(r"[ \t]+", " ", text).strip(), len(pages)


def parse_sitemap(xml: str) -> tuple[list[str], list[str]]:
    """Return (child_sitemaps, page_urls) from a sitemap or sitemap index."""
    locs = re.findall(r"<loc>\s*(.*?)\s*</loc>", xml, re.I)
    if "<sitemapindex" in xml.lower():
        return locs, []
    return [], locs


def score_url(url: str, keywords: dict[str, int]) -> int:
    path = urlparse(url).path.lower()
    tokens = set(re.split(r"[/\-_.]+", path))
    score = 0
    for kw, w in keywords.items():
        if "-" in kw:
            score += w if kw in path else 0
        elif kw in tokens:
            score += w
    if path.endswith((".pdf", ".docx", ".xlsx", ".pptx")) and keywords is DOC_KEYWORDS:
        score += 3
    return score


def pick_diverse(urls: list[tuple[int, str]], limit: int, per_section: int = 3) -> list[str]:
    """Highest-scoring URLs, but at most `per_section` from the same parent folder,
    so 800 near-identical profile pages don't crowd out everything else."""
    chosen, counts, seen = [], {}, set()
    for score, url in sorted(urls, key=lambda x: (-x[0], len(x[1]))):
        if score <= 0:
            break
        key = url.rstrip("/").lower()  # /about/leadership and /about/leadership/ are one page
        if key in seen:
            continue
        seen.add(key)
        parent = urlparse(url).netloc + "/".join(urlparse(url).path.rstrip("/").split("/")[:-1])
        if counts.get(parent, 0) >= per_section:
            continue
        counts[parent] = counts.get(parent, 0) + 1
        chosen.append(url)
        if len(chosen) >= limit:
            break
    return chosen


def is_crawlable(url: str) -> bool:
    return not SKIP_RE.search(urlparse(url).path)


LISTING_SEGMENTS = {"staff", "faculty", "team", "our-team", "directory", "people", "leadership", "administration",
                    "board", "trustees", "officers", "contact", "contacts", "employees", "personnel", "faculty-staff"}


def profile_folders(urls, min_siblings: int = 15) -> set[str]:
    """Folders that look like one-page-per-person collections (e.g. /faculty-staff/<name>/).

    A folder qualifies when it holds many children whose slugs look like names (2-4 alphabetic
    words, no digits) AND those children are leaves (people pages have no sub-pages, whereas
    /academics/computer-science/ does). Unless the folder name itself hints at people, the slug
    words must also be varied: surnames rarely repeat, program names repeat 'science', 'studies'."""
    from collections import Counter

    children: dict[str, set[str]] = {}
    paths = set()
    for u in urls:
        p = urlparse(u)
        segs = [s for s in p.path.lower().split("/") if s]
        paths.add(p.netloc + "/" + "/".join(segs))
        if len(segs) >= 2 and re.fullmatch(r"[a-z]+(?:-[a-z]+){1,3}", segs[-1]):
            children.setdefault(p.netloc + "/" + "/".join(segs[:-1]), set()).add(segs[-1])
    parents = {path.rsplit("/", 1)[0] for path in paths}
    out = set()
    for folder, slugs in children.items():
        if len(slugs) < min_siblings:
            continue
        with_subpages = sum(1 for s in slugs if f"{folder}/{s}" in parents)
        if with_subpages > 0.1 * len(slugs):
            continue
        hinted = any(h in folder.rsplit("/", 1)[-1] for h in PROFILE_FOLDER_HINTS)
        words = Counter(w for s in slugs for w in set(s.split("-")))
        if not hinted and words.most_common(1)[0][1] > 0.1 * len(slugs):
            continue
        out.add(folder)
    return out


PROFILE_FOLDER_HINTS = ("faculty", "staff", "people", "profile", "directory", "team", "bio", "person", "expert",
                        "employee", "member")


def people_page_score(url: str, folders: set[str]) -> int:
    """URL score for 'page listing many people'. Individual profiles in a profile folder are
    pushed down (the enrichment step visits those without spending LLM calls)."""
    score = score_url(url, PEOPLE_KEYWORDS)
    p = urlparse(url)
    segs = [s for s in p.path.lower().split("/") if s]
    parent = p.netloc + "/" + "/".join(segs[:-1]) if segs else ""
    if segs and parent in {f.lower() for f in folders}:
        return 1 if score > 0 else 0  # last resort: only used when no listing page is available
    if segs and segs[-1] in LISTING_SEGMENTS:
        score += 4
    elif segs and segs[-1].count("-") >= 4:  # 'faculty-and-staff-united-way-campaign' is an article, not a list
        score -= 2
    return score
