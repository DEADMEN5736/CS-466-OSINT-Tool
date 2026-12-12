"""Optional JavaScript rendering: shell detection, request filtering, and the crawler hook."""

from osint.tools import crawler, render


SHELL = '<html><body><div id="root"></div><noscript>Enable JavaScript</noscript><script src="/app.js"></script></body></html>'
RENDERED = "<html><body><h1>Staff</h1><p>Jane Doe, Director of IT, jdoe@example.edu</p></body></html>"


def test_needs_render_detects_app_shells():
    assert render.needs_render(SHELL, "Enable JavaScript")
    assert not render.needs_render(RENDERED, "Staff Jane Doe " * 40)
    assert not render.needs_render("<html><body><p>short</p></body></html>", "short")  # no scripts


def test_render_status_off_by_default(monkeypatch):
    monkeypatch.setattr(render, "RENDER_JS", False)
    render.render_status.cache_clear()
    try:
        ok, why = render.render_status()
        assert not ok and "OSINT_RENDER_JS" in why
    finally:
        render.render_status.cache_clear()


def test_render_raises_when_unavailable(monkeypatch):
    monkeypatch.setattr(render, "render_status", lambda: (False, "not installed"))
    try:
        render.render("https://www.example.edu/", "example.edu")
    except render.RenderError as e:
        assert "not installed" in str(e)
    else:
        raise AssertionError("expected RenderError")


def test_allow_request_applies_scope_and_public_host(monkeypatch):
    monkeypatch.setattr(crawler, "SSRF_GUARD", True)
    monkeypatch.setattr(crawler, "host_is_public", lambda h: (h != "intranet.example.edu", "private address"))
    assert render.allow_request("https://www.example.edu/api/people", "example.edu") == (True, "")
    assert render.allow_request("https://cdn.other.com/app.js", "example.edu") == (False, "out of scope")
    assert render.allow_request("https://intranet.example.edu/x", "example.edu") == (False, "private address")


class _Resp:
    def __init__(self, text):
        self.text, self.url, self.content = text, "https://www.example.edu/directory", text.encode()
        self.headers = {"Content-Type": "text/html"}


def _fetcher(monkeypatch, html):
    f = crawler.ScopedFetcher("example.edu")
    monkeypatch.setattr(f, "get", lambda url: _Resp(html))
    return f


def test_fetch_page_renders_shell_when_enabled(monkeypatch):
    monkeypatch.setattr(crawler, "render_status", lambda: (True, "ok"))
    seen = []
    monkeypatch.setattr(crawler, "render",
                        lambda url, scope, fetcher=None: seen.append((url, scope, fetcher)) or RENDERED)
    f = _fetcher(monkeypatch, SHELL)
    page = f.fetch_page("https://www.example.edu/directory")
    assert page.rendered and "jdoe@example.edu" in page.text
    assert seen == [("https://www.example.edu/directory", "example.edu", f)]   # robots/rate limit go along


def test_fetch_page_keeps_shell_when_disabled_or_failing(monkeypatch):
    monkeypatch.setattr(crawler, "render_status", lambda: (False, "off"))
    page = _fetcher(monkeypatch, SHELL).fetch_page("https://www.example.edu/directory")
    assert not page.rendered

    def boom(url, scope, fetcher=None):
        raise render.RenderError("timeout")

    monkeypatch.setattr(crawler, "render_status", lambda: (True, "ok"))
    monkeypatch.setattr(crawler, "render", boom)
    page = _fetcher(monkeypatch, SHELL).fetch_page("https://www.example.edu/directory")
    assert not page.rendered and page.html == SHELL


def test_normal_pages_are_never_rendered(monkeypatch):
    monkeypatch.setattr(crawler, "render_status", lambda: (True, "ok"))
    monkeypatch.setattr(crawler, "render", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rendered")))
    page = _fetcher(monkeypatch, RENDERED.replace("<p>", "<p>" + "text " * 100)).fetch_page("https://www.example.edu/x")
    assert not page.rendered


class _Req:
    def __init__(self, url, resource_type="fetch"):
        self.url, self.resource_type = url, resource_type


class _APIResp:
    def __init__(self, status=200, location=None):
        self.status = status
        self.headers = {"location": location} if location else {}


class _Route:
    """Playwright Route stand-in: answers fetch() from `answers` (url -> response) and records everything."""

    def __init__(self, url, answers, resource_type="fetch"):
        self.request = _Req(url, resource_type)
        self.answers, self.fetched, self.outcome = answers, [], None

    def fetch(self, url, max_redirects):
        assert max_redirects == 0                       # the browser/Playwright never follows redirects itself
        self.fetched.append(url)
        return self.answers.get(url, _APIResp(200))

    def fulfill(self, response):
        self.outcome = ("fulfilled", response)

    def abort(self):
        self.outcome = ("aborted", None)


class _Guard:
    """The run's fetcher, as far as the renderer uses it: robots.txt and the rate limit."""

    def __init__(self, disallow=()):
        self.disallow, self.throttled = disallow, 0

    def robots_allows(self, url):
        return not any(d in url for d in self.disallow)

    def _throttle(self):
        self.throttled += 1


def test_rendered_request_redirecting_out_of_scope_is_never_sent():
    from osint.audit import AUDIT

    AUDIT.reset()
    route = _Route("https://www.example.edu/api/staff",
                   {"https://www.example.edu/api/staff": _APIResp(302, "https://tracker.other.com/collect")})
    render.route_handler("example.edu", _Guard())(route)
    assert route.outcome[0] == "aborted"
    assert route.fetched == ["https://www.example.edu/api/staff"]          # the off-scope hop was not requested
    blocked = [e for e in AUDIT.entries() if e["kind"] == "blocked"]
    assert blocked and blocked[0]["url"] == "https://tracker.other.com/collect"
    assert "redirect from https://www.example.edu/api/staff" in blocked[0]["detail"]


def test_rendered_request_follows_in_scope_redirects_hop_by_hop():
    guard = _Guard()
    route = _Route("https://www.example.edu/api/v1/staff",
                   {"https://www.example.edu/api/v1/staff": _APIResp(301, "/api/v2/staff")})
    render.route_handler("example.edu", guard)(route)
    assert route.fetched == ["https://www.example.edu/api/v1/staff", "https://www.example.edu/api/v2/staff"]
    assert route.outcome[0] == "fulfilled" and route.outcome[1].status == 200
    assert guard.throttled == 2                                              # each hop waits its turn


def test_rendered_requests_honor_robots_and_skip_media():
    guard = _Guard(disallow=("/private/",))
    route = _Route("https://www.example.edu/private/people.json", {})
    render.route_handler("example.edu", guard)(route)
    assert route.outcome[0] == "aborted" and route.fetched == []
    img = _Route("https://www.example.edu/a.jpg", {}, resource_type="image")
    render.route_handler("example.edu", guard)(img)
    assert img.outcome[0] == "aborted" and img.fetched == [] and guard.throttled == 0


def test_rendered_redirect_loops_stop():
    loop = {"https://www.example.edu/a": _APIResp(302, "/b"), "https://www.example.edu/b": _APIResp(302, "/a")}
    route = _Route("https://www.example.edu/a", loop)
    render.route_handler("example.edu")(route)
    assert route.outcome[0] == "aborted" and len(route.fetched) == render.MAX_REDIRECTS + 1
