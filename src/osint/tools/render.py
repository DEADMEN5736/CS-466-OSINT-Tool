"""Optional JavaScript rendering for directories that only appear after scripts run.

Some staff directories are empty HTML shells filled in by JavaScript (React/Vue apps, AJAX
directories). With OSINT_RENDER_JS=1 and Playwright installed, such pages are rendered in headless
Chromium. The same rules as the crawl apply inside the browser:
  * the page itself was already fetched through ScopedFetcher (scope, robots.txt, rate limit);
  * every request the page makes is intercepted: only in-scope hosts that resolve to public
    addresses are allowed, everything else is aborted;
  * images, media and fonts are never loaded;
  * each allowed or blocked request is written to the audit log.

Setup (once): pip install playwright && python -m playwright install chromium
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from urllib.parse import urlparse

from ..audit import AUDIT

RENDER_JS = os.getenv("OSINT_RENDER_JS", "0").strip().lower() in ("1", "true", "yes")
RENDER_TIMEOUT_MS = int(float(os.getenv("OSINT_RENDER_TIMEOUT", "20")) * 1000)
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


def render(url: str, scope: str) -> str:
    """Rendered HTML of `url`. Raises RenderError."""
    ok, why = render_status()
    if not ok:
        raise RenderError(why)
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    from ..config import SETTINGS

    def route(r):
        req = r.request
        if req.resource_type in SKIP_TYPES:
            return r.abort()
        allowed, reason = allow_request(req.url, scope)
        if not allowed:
            AUDIT.record("blocked", req.url, f"render: {reason}", req.resource_type)
            return r.abort()
        AUDIT.record("target", req.url, "rendered", req.resource_type)
        return r.continue_()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_page(user_agent=SETTINGS.user_agent, java_script_enabled=True)
                page.route("**/*", route)
                page.goto(url, wait_until="networkidle", timeout=RENDER_TIMEOUT_MS)
                return page.content()
            finally:
                browser.close()
    except PlaywrightError as e:
        raise RenderError(f"Rendering failed for {url}: {e}") from e
