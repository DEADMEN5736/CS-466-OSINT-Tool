"""Optional JavaScript rendering for directories that only appear after scripts run.

Some staff directories are empty HTML shells filled in by JavaScript (React/Vue apps, AJAX
directories). With OSINT_RENDER_JS=1 and Playwright installed, such pages are rendered in headless
Chromium. The same rules as the crawl apply inside the browser:
  * the page itself was already fetched through ScopedFetcher (scope, robots.txt, rate limit);
  * every request the page makes is intercepted and sent by the tool itself, one redirect hop at a
    time: each URL (including every redirect target) must be in scope, resolve to public addresses and
    be allowed by robots.txt, and requests go through the crawl's rate limit. The browser's own
    redirect handling is not used, because Playwright does not show redirect hops to the route handler:
    an in-scope script URL answering "302 -> another host" was followed without any check;
  * images, media and fonts are never loaded;
  * each allowed or blocked request is written to the audit log.

Setup (once): pip install playwright && python -m playwright install chromium
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from urllib.parse import urljoin, urlparse

from ..audit import AUDIT

RENDER_JS = os.getenv("OSINT_RENDER_JS", "0").strip().lower() in ("1", "true", "yes")
RENDER_TIMEOUT_MS = int(float(os.getenv("OSINT_RENDER_TIMEOUT", "20")) * 1000)
MAX_REDIRECTS = 5
SKIP_TYPES = {"image", "media", "font"}
SHELL_MARKERS = re.compile(r'id=["\'](root|app|__next|__nuxt)["\']|enable javascript|requires javascript|'
                           r"<noscript>|ng-app|data-reactroot", re.I)


class RenderError(RuntimeError):
    pass


def needs_render(html: str, text: str) -> bool:
    """A page that is mostly script with little visible text and an app-shell marker."""
    return len(text) < 400 and "<script" in html.lower() and bool(SHELL_MARKERS.search(html))


@lru_cache(maxsize=1)
def render_status() -> tuple[bool, str]:
    if not RENDER_JS:
        return False, "off (set OSINT_RENDER_JS=1)"
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        return False, "Playwright is not installed (pip install playwright; python -m playwright install chromium)"
    return True, "headless Chromium via Playwright"


def allow_request(url: str, scope: str) -> tuple[bool, str]:
    """Same scope and public-host rules as the crawler, for requests made by page scripts."""
    from .crawler import SSRF_GUARD, host_is_public, in_scope

    if not in_scope(url, scope):
        return False, "out of scope"
    if SSRF_GUARD:
        ok, why = host_is_public(urlparse(url).hostname or "")
        if not ok:
            return False, why
    return True, ""


def route_handler(scope: str, fetcher=None):
    """Playwright route handler enforcing the crawl's rules on every request a rendered page makes.

    `fetcher` (the run's ScopedFetcher) adds its robots.txt rules and rate limit; without it only the
    scope and public-host checks apply. Every hop is checked before it is sent."""

    def refused(url: str) -> str | None:
        allowed, reason = allow_request(url, scope)
        if not allowed:
            return reason
        if fetcher is not None and not fetcher.robots_allows(url):
            return "robots.txt"
        return None

    def route(r) -> None:
        req = r.request
        if req.resource_type in SKIP_TYPES:
            r.abort()
            return
        current, came_from = req.url, None
        for _ in range(MAX_REDIRECTS + 1):
            why = refused(current)
            if why:
                AUDIT.record("blocked", current, f"render: {why}",
                             req.resource_type + (f"; redirect from {came_from}" if came_from else ""))
                r.abort()
                return
            if fetcher is not None:
                fetcher._throttle()  # the crawl's rate limit applies to the page's own requests too
            try:
                resp = r.fetch(url=current, max_redirects=0)  # we follow redirects, one checked hop at a time
            except Exception as e:  # network error, or a Playwright without max_redirects: never let it through
                AUDIT.record("target", current, "render: error", f"{req.resource_type}; {type(e).__name__}")
                r.abort()
                return
            AUDIT.record("target", current, f"rendered (HTTP {resp.status})",
                         req.resource_type + (f"; redirect from {came_from}" if came_from else ""))
            location = (resp.headers or {}).get("location")
            if 300 <= resp.status < 400 and location:
                came_from, current = current, urljoin(current, location)
                continue
            r.fulfill(response=resp)
            return
        AUDIT.record("blocked", current, "render: too many redirects", req.resource_type)
        r.abort()

    return route


def render(url: str, scope: str, fetcher=None) -> str:
    """Rendered HTML of `url`. Raises RenderError."""
    ok, why = render_status()
    if not ok:
        raise RenderError(why)
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    from ..config import SETTINGS

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_page(user_agent=SETTINGS.user_agent, java_script_enabled=True)
                page.route("**/*", route_handler(scope, fetcher))
                page.goto(url, wait_until="networkidle", timeout=RENDER_TIMEOUT_MS)
                return page.content()
            finally:
                browser.close()
    except PlaywrightError as e:
        raise RenderError(f"Rendering failed for {url}: {e}") from e
