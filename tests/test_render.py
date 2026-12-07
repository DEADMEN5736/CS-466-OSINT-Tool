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
    monkeypatch.setattr(crawler, "render", lambda url, scope: seen.append((url, scope)) or RENDERED)
    page = _fetcher(monkeypatch, SHELL).fetch_page("https://www.example.edu/directory")
    assert page.rendered and "jdoe@example.edu" in page.text
    assert seen == [("https://www.example.edu/directory", "example.edu")]


def test_fetch_page_keeps_shell_when_disabled_or_failing(monkeypatch):
    monkeypatch.setattr(crawler, "render_status", lambda: (False, "off"))
    page = _fetcher(monkeypatch, SHELL).fetch_page("https://www.example.edu/directory")
    assert not page.rendered

    def boom(url, scope):
        raise render.RenderError("timeout")

    monkeypatch.setattr(crawler, "render_status", lambda: (True, "ok"))
    monkeypatch.setattr(crawler, "render", boom)
    page = _fetcher(monkeypatch, SHELL).fetch_page("https://www.example.edu/directory")
    assert not page.rendered and page.html == SHELL


def test_normal_pages_are_never_rendered(monkeypatch):
    monkeypatch.setattr(crawler, "render_status", lambda: (True, "ok"))
    monkeypatch.setattr(crawler, "render", lambda *a: (_ for _ in ()).throw(AssertionError("rendered")))
    page = _fetcher(monkeypatch, RENDERED.replace("<p>", "<p>" + "text " * 100)).fetch_page("https://www.example.edu/x")
    assert not page.rendered
