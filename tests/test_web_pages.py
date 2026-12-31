"""What `web_fetch` hands the model.

It used to be the source of the page, cut at 16,000 characters. On 61 of 82 real articles that was
not one sentence of the article, and the model then "summarised" them. Errors of the site counted
as pages, pictures and PDF files came as noise, and a slow server held a reply for as long as it
liked.

The pages come from a server on this machine. Names ending in ".test" lead to it, and look like
public addresses to the check that keeps a page from leading to this computer.
"""

from __future__ import annotations

import contextlib
import http.server
import io
import re
import socket
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from requests.adapters import HTTPAdapter

from cagentic import github, hang_up, model_hub, providers, updater, web, web_text
from cagentic.tools import ToolContext, t_web_fetch

PROSE = (
    "The harbour of Lindau was built in 1856, and since then its lion looks out over the lake, "
    "towards the mountains. "
)


def _article(paragraphs: int = 6) -> str:
    return "".join(f"<p>Paragraph {n}. {PROSE}{PROSE}</p>" for n in range(1, paragraphs + 1))


def _page(body: str, title: str = "The lion of Lindau - Lake News", head: str = "") -> str:
    return (
        f"<!DOCTYPE html><html><head><title>{title}</title>{head}</head><body>{body}</body></html>"
    )


@pytest.fixture
def site(monkeypatch):
    """A web of one server. `site.pages[address without the scheme]` is a page: text, bytes, or a
    function that is given the request. Without a network, `site.online` is False."""
    pages: dict[str, object] = {}
    asked: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            name = self.headers["Host"] + self.path
            asked.append(name)
            page = pages.get(name)
            if callable(page):
                page(self)
            elif page is None:
                self.answer("<h1>Not found</h1>", status=404)
            else:
                self.answer(page)

        def answer(self, body, kind="text/html; charset=utf-8", status=200, **headers) -> None:
            data = body.encode() if isinstance(body, str) else body
            self.send_response(status)
            if kind:
                self.send_header("Content-Type", kind)
            for key, value in {"Content-Length": len(data), **headers}.items():
                self.send_header(key.replace("_", "-"), str(value))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.handle_error = lambda *args: None  # type: ignore[method-assign]
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    real = socket.getaddrinfo
    web_of_one = SimpleNamespace(pages=pages, asked=asked, online=True)

    def lookup(host, port, *args, **kwargs):
        if not str(host).endswith((".test", ".com")):
            return real(host, port, *args, **kwargs)
        if host == "nowhere.test" or not web_of_one.online:
            raise socket.gaierror(-2, "Name or service not known")
        public = "192.168.1.10" if host == "inside.test" else "93.184.216.34"
        to = (public, 0) if port is None else ("127.0.0.1", server.server_port)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", to)]

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "*")
    web._LATELY.clear()
    yield web_of_one
    server.shutdown()
    server.server_close()


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(root=tmp_path)


# ------------------------------------------------------- the article ----


def test_the_model_gets_the_article_and_not_the_source(site, ctx):
    scripts = "<script>var a = 1;</script>" * 2000  # more than one answer holds
    menu = "<nav><ul><li><a href='/a'>Weather</a><li><a href='/b'>Sport</a></ul></nav>"
    comments = f"<div id='comments'><p>{PROSE}First!</p><p>{PROSE}Second!</p></div>"
    cookies = (
        "<div class='cookie-banner'><p>We value your privacy, and so do our partners.</p></div>"
    )
    site.pages["news.test/lion"] = _page(
        f"{menu}{cookies}<article><h1>The lion of Lindau</h1>{_article()}</article>{comments}",
        head=scripts + '<meta property="article:published_time" content="2026-03-01T08:00:00Z">',
    )
    out = t_web_fetch({"url": "http://news.test/lion"}, ctx)
    lines = out.splitlines()
    assert lines[:3] == [
        "The lion of Lindau - Lake News",
        "http://news.test/lion",
        "Published 2026-03-01",
    ]
    assert "Paragraph 1. The harbour of Lindau" in out and "Paragraph 6." in out
    for noise in ("<", "var a", "Weather", "First!", "We value your privacy"):
        assert noise not in out, noise
    # The model is told that this isn't all, and how to get at it.
    assert 'view="everything"' in lines[-1]


def test_a_long_page_can_be_read_to_its_end(site, ctx):
    """It was cut at 16,000 characters with "ask for a smaller part", and there was no way to."""
    site.pages["news.test/long"] = _page(f"<article>{_article(200)}</article>")
    first = t_web_fetch({"url": "http://news.test/long"}, ctx)
    count = int(re.search(r"\[Part 1 of (\d+); part=2 reads on\.", first).group(1))
    assert count > 2
    parts = [first] + [
        t_web_fetch({"url": "http://news.test/long", "part": n}, ctx) for n in range(2, count + 1)
    ]
    for n in range(1, 201):
        assert sum(f"Paragraph {n}. " in part for part in parts) == 1, n
    assert f"[Part {count} of {count}, the end." in parts[-1]
    assert site.asked == ["news.test/long"], "the next part is there already"
    assert t_web_fetch({"url": "http://news.test/long", "part": count + 1}, ctx).startswith(
        f"ERROR: this page has only {count} parts"
    )


def test_a_page_takes_a_quarter_of_a_small_window(site, ctx):
    """An answer longer than the window lost its middle, and the model read two ends of a page."""
    site.pages["news.test/long"] = _page(f"<article>{_article(200)}</article>")
    ctx.engine = SimpleNamespace(context_window=lambda ask=True: 4096, config={})
    assert 3000 < len(t_web_fetch({"url": "http://news.test/long"}, ctx)) < 5000


def test_a_list_of_headlines_comes_with_its_addresses(site, ctx):
    rows = "".join(
        f'<li><a href="/story/{n}?a=1&amp;b=2">Story number {n} of the day</a></li>'
        for n in range(30)
    )
    site.pages["news.test/"] = _page(f"<ul>{rows}</ul>", title="Lake News")
    out = t_web_fetch({"url": "http://news.test/"}, ctx)
    assert "- [Story number 7 of the day](http://news.test/story/7?a=1&b=2)" in out


def test_everything_and_the_source_can_be_asked_for(site, ctx):
    site.pages["news.test/lion"] = _page(
        f"<nav><a href='/sport'>Sport</a></nav><article>{_article()}</article>"
    )
    everything = t_web_fetch({"url": "http://news.test/lion", "view": "everything"}, ctx)
    assert "[Sport](http://news.test/sport)" in everything and "Paragraph 6." in everything
    source = t_web_fetch({"url": "http://news.test/lion", "view": "source"}, ctx)
    assert "<nav><a href='/sport'>" in source


def test_text_keeps_its_headings_lists_tables_code_and_formulas():
    page = _page(
        "<article><h1>Bread</h1><p>What you need, in the order in which you need it:</p>"
        "<ol><li>Flour<li>Water<ul><li>warm<li>not hot</ul></ol>"
        "<h2>Times</h2><table><tr><th>Loaf</th><th>Minutes</th></tr>"
        "<tr><td>Small</td><td>25</td></tr><tr><td>Large</td><td>45</td></tr></table>"
        "<pre>bake(\n    'loaf',\n)</pre><p>Call <code>bake</code> with "
        "<math alttext='{\\displaystyle x^{2}}'><mi>x</mi><mn>2</mn></math>.</p>"
        f"{_article(3)}</article>"
    )
    text = web_text.read(page, "http://food.test/").text
    assert "# Bread" in text and "## Times" in text
    assert "1. Flour\n2. Water\n\n  - warm\n  - not hot" in text
    assert "Loaf | Minutes\nSmall | 25\nLarge | 45" in text
    assert "```\nbake(\n    'loaf',\n)\n```" in text
    assert "Call `bake` with x^{2}." in text


def test_code_is_read_whole_where_its_names_are_buttons():
    """On nodejs.org every name in an example explains itself when the mouse is over it, and those
    are buttons: "const {  } = ('node:http');"."""
    line = (
        "<span class='line'><span>const { </span><span><button class='twoslash-hover'>createServer"
        "</button></span><span> } = </span><button data-state='closed'>require</button>"
        "('node:http');</span>"
    )
    copy = "<button aria-label='Copy code'>Copy</button>"
    body = f"<pre><code>{line}{copy}</code>{copy}</pre>{copy}{_article()}"
    text = web_text.read(_page(body), "http://code.test/").text
    assert "```\nconst { createServer } = require('node:http');\n```" in text
    assert "Copy" not in text


@pytest.mark.parametrize(
    "wrapped",
    [
        "<form id='aspnetForm'>{}</form>",
        "<div class='modal'>{}</div>",
        "<div style='display:none' class='js-only'>{}</div>",
    ],
)
def test_a_page_whose_own_code_calls_the_article_something_else_is_still_read(wrapped):
    body = wrapped.format(f"<h1>The lion of Lindau</h1>{_article()}")
    assert "Paragraph 3." in web_text.read(_page(body), "http://news.test/").text


def test_an_article_in_several_pieces_is_read_whole():
    """One of its pieces held most of the text, so the others were left out."""
    piece = "<div class='story-body'>{}</div>"
    body = piece.format("<p>It began in spring, with a letter, and nobody knew who wrote it.</p>")
    body += "<div class='ad-unit'>Buy a boat!</div>" + piece.format(_article(12))
    text = web_text.read(_page(body), "http://news.test/").text
    assert "It began in spring" in text and "Paragraph 12." in text and "boat" not in text


def test_a_page_made_to_be_slow_is_not():
    """Numbering one list looked at the whole list for each of its rows: 87 seconds for 1 MB."""
    began = time.monotonic()
    web_text.read("<ol>" + "<li><a href=x>a</a></li>" * 20_000 + "</ol>", "http://slow.test/")
    web_text.read("<div>" * 50_000 + "x", "http://slow.test/")
    assert time.monotonic() - began < 20


# ---------------------------------------------------------- letters ----


@pytest.mark.parametrize(
    ("data", "kind"),
    [
        # Most sites say it in the page only, and `requests` then took them for ISO-8859-1.
        (_page("{}", head='<meta charset="utf-8">').encode(), "text/html"),
        (_page("{}").encode(), "text/html; charset=iso-8859-1"),  # a server that is wrong
        (_page("{}", head='<meta charset="windows-1254">').encode("cp1254"), "text/html"),
        (_page("{}").encode("cp1254"), "text/html; charset=windows-1254"),
        (_page("{}").encode("utf-16"), "text/html; charset=utf-16"),
    ],
)
def test_letters_beyond_ascii_come_through(site, ctx, data, kind):
    words = "Şu çılgın Türkler ağaç gölgesinde güneşi bekliyor, sonra ışığa yürüyor. " * 4
    codec = "utf-16-le" if data[:2] == b"\xff\xfe" else "cp1254" if b"1254" in data else "utf-8"
    codec = "cp1254" if "1254" in kind else codec
    body = data.replace("{}".encode(codec), f"<p>{words}</p>".encode(codec))
    site.pages["haber.test/"] = lambda request: request.answer(body, kind)
    assert "Şu çılgın Türkler ağaç gölgesinde" in t_web_fetch({"url": "http://haber.test/"}, ctx)


# ----------------------------------------------------- not a page ----


@pytest.mark.parametrize(
    ("status", "says"),
    [
        (404, "news.test has no page at this address (404)"),
        (403, "news.test doesn't let programs read this page (403)"),
        (401, "only to people who are signed in"),
        (429, "too many requests"),
        (503, "a problem of its own at the moment (503)"),
    ],
)
def test_an_error_of_the_site_is_not_a_page(site, ctx, status, says):
    """It counted as one: "Fetched a page", and the model reported what the error page said."""
    site.pages["news.test/x"] = lambda request: request.answer(_page(_article()), status=status)
    out = t_web_fetch({"url": "http://news.test/x"}, ctx)
    assert out.startswith("ERROR: ") and says in out
    assert "Paragraph" not in out


def test_what_an_interface_says_about_the_error_reaches_the_model(site, ctx):
    site.pages["api.test/v1"] = lambda request: request.answer(
        '{"error": "the parameter city is missing"}', "application/json", 400
    )
    out = t_web_fetch({"url": "http://api.test/v1"}, ctx)
    assert out.startswith("ERROR: ") and "the parameter city is missing" in out


@pytest.mark.parametrize("title", ["Just a moment...", "Access denied", "Are you a robot?"])
def test_a_check_for_bots_is_not_the_page(site, ctx, title):
    site.pages["shop.test/"] = _page("<p>Checking your browser before you go on.</p>", title=title)
    out = t_web_fetch({"url": "http://shop.test/"}, ctx)
    assert out.startswith("ERROR: shop.test doesn't let programs read this page")


def test_a_page_made_by_javascript_says_so(site, ctx):
    """The model got "You need to enable JavaScript to run this app." and nothing to do next."""
    site.pages["app.test/"] = _page(
        "<noscript>You need to enable JavaScript to run this app.</noscript><div id='root'></div>",
        title="Recipes",
        head='<meta name="description" content="Bread from all over the world.">',
    )
    out = t_web_fetch({"url": "http://app.test/"}, ctx)
    assert out.startswith("ERROR: Recipes only shows its text in a browser")
    assert "Bread from all over the world." in out and "web_search" in out
    ctx.state = SimpleNamespace(
        browser=SimpleNamespace(at_hand=lambda: True), tool_groups={"web", "browser"}
    )
    assert "browser_open" in t_web_fetch({"url": "http://app.test/"}, ctx)


def test_a_picture_is_refused_before_it_is_downloaded(site, ctx):
    """Its bytes came as text, thousands of tokens of them."""

    def picture(request) -> None:
        request.send_response(200)
        request.send_header("Content-Type", "image/png")
        request.send_header("Content-Length", "50000000")
        request.end_headers()
        time.sleep(3)

    site.pages["news.test/lion.png"] = picture
    began = time.monotonic()
    out = t_web_fetch({"url": "http://news.test/lion.png"}, ctx)
    assert out.startswith("ERROR: this address is a picture (image/png, 50 MB)")
    assert time.monotonic() - began < 2


def test_a_file_without_a_kind_is_looked_at(site, ctx):
    site.pages["files.test/a.bin"] = lambda r: r.answer(b"\0\1\2" * 500, "application/octet-stream")
    site.pages["files.test/notes"] = lambda r: r.answer("line one\nline two", None)
    site.pages["files.test/page"] = lambda r: r.answer(_page(_article()), None)
    assert t_web_fetch({"url": "http://files.test/a.bin"}, ctx).startswith("ERROR: this address is")
    assert "line one\nline two" in t_web_fetch({"url": "http://files.test/notes"}, ctx)
    assert "<p>" not in t_web_fetch({"url": "http://files.test/page"}, ctx)


def test_a_word_document_is_read(site, ctx):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
        archive.writestr(
            "word/document.xml",
            f"<w:document {ns}><w:body><w:p><w:r><w:t>The lease ends in May.</w:t></w:r></w:p>"
            "</w:body></w:document>",
        )
    kind = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    site.pages["files.test/get?id=7"] = lambda request: request.answer(packed.getvalue(), kind)
    assert "The lease ends in May." in t_web_fetch({"url": "http://files.test/get?id=7"}, ctx)


def test_a_pdf_that_is_none_says_so(site, ctx):
    site.pages["files.test/a.pdf"] = lambda r: r.answer(b"%PDF-1.4 broken", "application/pdf")
    out = t_web_fetch({"url": "http://files.test/a.pdf"}, ctx)
    assert out.startswith("ERROR: ") and "http://files.test/a.pdf" in out
    assert "Traceback" not in out and "PdfReadError" not in out


# -------------------------------------------------------- addresses ----


@pytest.mark.parametrize(
    "typed", ["news.test/lion", "<http://news.test/lion>", "[The lion](http://news.test/lion)"]
)
def test_an_address_is_understood_the_way_people_write_it(site, ctx, typed):
    """ "url must be http:// or https://", and a small model gave up on the page.

    The site here has no https, as some still don't; whoever leaves it out gets the page anyway.
    """
    site.pages["news.test/lion"] = _page(f"<article>{_article()}</article>")
    assert "Paragraph 6." in t_web_fetch({"url": typed}, ctx)


@pytest.mark.parametrize(
    ("url", "says"),
    [
        ("file:///srv/my%20notes.txt", f"read_file opens it: path={Path('/srv/my notes.txt')}"),
        ("C:\\Users\\me\\page.html", "read_file"),
        ("mailto:someone@news.test", "web pages only"),
        ("the lion of Lindau", "web_search"),
        ("http://nowhere.test/", "there is no site called nowhere.test.\nweb_search"),
        ("http://inside.test/", "run_bash"),
        ("localhost:3000", "run_bash"),
        ("http://127.0.0.1/", "run_bash"),
        ("http://[::1]:8700/", "run_bash"),
    ],
)
def test_what_is_not_on_the_web_is_refused_with_a_way_on(site, ctx, url, says):
    out = t_web_fetch({"url": url}, ctx)
    assert out.startswith("ERROR: ") and says in out
    assert not site.asked


def test_without_internet_the_person_is_asked_about_it(site, ctx):
    """ "refusing to fetch internal/blocked address (could not resolve host…)" was the answer, and
    later one that left it open whether there is no such site or no internet."""
    site.online = False
    said = "can't reach news.test. Is this computer online?"
    for typed in ("http://news.test/lion", "news.test"):  # the second is tried with http as well
        first, rest = t_web_fetch({"url": typed}, ctx).split("\n", 1)
        assert first == f"ERROR: {said}"
        assert "tell the person" in rest


def test_stop_does_not_wait_until_the_system_has_looked_a_name_up(monkeypatch):
    """Without internet Windows takes ten seconds and more over a name, and nothing interrupts it:
    a page went on for 11 seconds after Stop, and a search, which asks two engines, for 23."""
    asked, over, really = [], threading.Event(), socket.getaddrinfo

    def lookup(host, *args, **kwargs):
        if host in ("127.0.0.1", "localhost"):
            return really(host, *args, **kwargs)  # a thread that another test left behind
        asked.append(host)
        over.wait(30)
        raise socket.gaierror(-3, "Temporary failure in name resolution")

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(web, "_ddg_rests_until", 0.0)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "*")
    try:
        for work, name in (
            (lambda: web.fetch("https://news.test/"), "news.test"),
            (lambda: web.search("the lion of Lindau"), "html.duckduckgo.com"),
        ):
            asked.clear()
            call = hang_up.Call()
            threading.Timer(0.3, call.hang_up).start()
            began = time.monotonic()
            with hang_up.on(call):
                out = work()
            assert time.monotonic() - began < 2
            # Not that the computer is offline, which the next message would then go by.
            assert "stopped" in out and "online" not in out and "offline" not in out
            assert asked == [name]  # and nothing else is begun
    finally:
        over.set()


def test_a_page_cannot_lead_to_this_computer(site, ctx):
    for name, to in {
        "a": "http://inside.test/",
        "b": "http://127.0.0.1:1/",
        "c": "file:///etc",
    }.items():
        site.pages[f"news.test/{name}"] = lambda request, to=to: request.answer(
            "", status=302, Location=to
        )
        assert t_web_fetch({"url": f"http://news.test/{name}"}, ctx).startswith("ERROR: web_fetch")
    site.pages["news.test/d"] = _page(
        "Moving…", head='<meta http-equiv="refresh" content="0; url=http://inside.test/">'
    )
    assert t_web_fetch({"url": "http://news.test/d"}, ctx).startswith("ERROR: web_fetch")
    assert not any(name.startswith("inside") for name in site.asked)


def test_a_page_that_moved_is_followed(site, ctx):
    """Also by a site that first sets a cookie and then sends its reader back to the same page."""

    def welcome(request) -> None:
        if "seen=1" in request.headers.get("Cookie", ""):
            request.answer(_page(f"<article>{_article()}</article>"))
        else:
            request.answer("", status=302, Location="/lion", Set_Cookie="seen=1; Path=/")

    site.pages["news.test/lion"] = welcome
    site.pages["news.test/old"] = _page(
        "Moved.", head="<meta http-equiv=refresh content='0;URL=/lion'>"
    )
    out = t_web_fetch({"url": "http://news.test/old"}, ctx)
    assert "Paragraph 6." in out and out.splitlines()[1] == "http://news.test/lion"


def test_a_page_that_leads_in_circles_ends(site, ctx):
    site.pages["news.test/a"] = lambda r: r.answer("", status=302, Location="/a")
    assert "in circles" in t_web_fetch({"url": "http://news.test/a"}, ctx)


# ------------------------------------------------- slow and broken ----


def test_a_connection_that_breaks_off_keeps_what_came(site, ctx):
    """The model got the exception, word for word, instead of the half of the article there was."""

    def broken(request) -> None:
        body = _page(f"<article>{_article(8)}").encode()
        request.send_response(200)
        request.send_header("Content-Type", "text/html")
        request.send_header("Content-Length", str(len(body) * 2))
        request.end_headers()
        request.wfile.write(body)
        request.close_connection = True

    site.pages["news.test/half"] = broken
    out = t_web_fetch({"url": "http://news.test/half"}, ctx)
    assert "Paragraph 8." in out and "the connection broke off" in out


@pytest.fixture
def drip(site):
    """A page that never ends: one letter every tenth of a second."""
    gone = threading.Event()

    def page(request) -> None:
        request.send_response(200)
        request.send_header("Content-Type", "text/html")
        request.end_headers()
        with pytest.raises(OSError):
            while True:
                request.wfile.write(b"a")
                time.sleep(0.1)
        gone.set()

    site.pages["slow.test/"] = page
    return gone


def test_a_page_that_never_ends_has_a_limit(site, ctx, drip, monkeypatch):
    """`requests` counts from one piece of data to the next, so this went on for ever."""
    monkeypatch.setattr(web, "_SECONDS", 1.0)
    began = time.monotonic()
    out = t_web_fetch({"url": "http://slow.test/"}, ctx)
    assert time.monotonic() - began < 5
    assert "had not come" in out or "did not finish" in out


def test_a_page_we_stopped_reading_does_not_pass_for_a_whole_one() -> None:
    """A Mac gives no error for a connection we ended ourselves, only the end of the data."""
    call = hang_up.Call()
    call.hang_up()
    page = SimpleNamespace(
        headers={"Content-Type": "text/html"},
        status_code=200,
        raw=SimpleNamespace(),
        iter_content=lambda _size: iter([b"aaaa"]),
    )
    assert "had not come" in web._received(page, "http://slow.test/", call).note


def test_stop_ends_a_download(site, ctx, drip):
    call = hang_up.Call()
    threading.Timer(0.5, call.hang_up).start()
    began = time.monotonic()
    with hang_up.on(call):
        t_web_fetch({"url": "http://slow.test/"}, ctx)
    assert time.monotonic() - began < 5
    assert drip.wait(5), "the site still sends"


def test_a_page_far_too_big_is_cut_off(site, ctx, monkeypatch):
    monkeypatch.setattr(web, "_MOST_OF_A_PAGE", 200_000)
    site.pages["news.test/big"] = _page(f"<article>{_article(4000)}</article>")
    out = t_web_fetch({"url": "http://news.test/big"}, ctx)
    assert "Paragraph 1." in out and "the page is larger than 200 KB" in out


# ----------------------------------------------------- certificates ----

_ANTIVIRUS = """-----BEGIN CERTIFICATE-----
MIIBmjCCAUGgAwIBAgIUJKpteQ0N25QgqI9kBdECAI3lRXMwCgYIKoZIzj0EAwIw
FjEUMBIGA1UEAwwLc2VjdXJlLnRlc3QwIBcNMjYxMjI1MTc0ODQ2WhgPMjEyNjEy
MDExNzQ4NDZaMBYxFDASBgNVBAMMC3NlY3VyZS50ZXN0MFkwEwYHKoZIzj0CAQYI
KoZIzj0DAQcDQgAEggG714q/WapkAO48xKHm8GgVd+/nBqadt4SNLOIAdx5wnFkn
Whmqfi8A8rGzIz1JogbSuxxUkF7hr4JojZkLOKNrMGkwHQYDVR0OBBYEFMy56bYH
iENm9EBsgsYu/epVPJPxMB8GA1UdIwQYMBaAFMy56bYHiENm9EBsgsYu/epVPJPx
MBYGA1UdEQQPMA2CC3NlY3VyZS50ZXN0MA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZI
zj0EAwIDRwAwRAIgOOqwoywfNBEB+fvLwSpFi6aUBQkaewLOsJSxz26YGnQCIFEG
R4edM64hGFh1MvKh9kaxVQNn2+JOmsBGfsLAtJh+
-----END CERTIFICATE-----
"""


def test_a_certificate_that_the_computer_trusts_is_trusted(tmp_path: Path, monkeypatch):
    """An antivirus program or a school that reads https on its way adds its certificate to the
    computer. Every browser took it; here each page and each search failed."""
    bundle = tmp_path / "computer.pem"
    bundle.write_text(_ANTIVIRUS, encoding="ascii")
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    hang_up.trusted.cache_clear()
    try:
        names = [dict(part[0] for part in c["subject"]) for c in hang_up.trusted().get_ca_certs()]
        assert {"commonName": "secure.test"} in names
        with web._within(5, verify=True) as (_, call):
            assert call.adapter is not None
            used = call.adapter.poolmanager.connection_pool_kw["ssl_context"]
            through = call.adapter.proxy_manager_for("http://proxy.test:8080")
        assert used is hang_up.trusted()
        assert through.connection_pool_kw["ssl_context"] is hang_up.trusted()
        assert used.check_hostname and used.verify_mode.name == "CERT_REQUIRED"
        # Switched off by the person, it must not come back through this door. Nor may it be
        # switched off for the others: they all use this one object.
        with web._within(5, verify=False) as (session, call):
            assert call.adapter is None
            with pytest.raises(requests.ConnectionError):
                session.get("https://127.0.0.1:9", verify=False)
            assert "ssl_context" not in call.adapter.poolmanager.connection_pool_kw
        assert hang_up.trusted().verify_mode.name == "CERT_REQUIRED"
    finally:
        hang_up.trusted.cache_clear()


def test_updates_and_the_model_search_trust_what_the_computer_trusts(tmp_path: Path, monkeypatch):
    """The same schools and antivirus programs: cloud models and pages got through by then, but
    no model was ever found and no update came."""
    used = {}

    def answer(adapter, request, **_kw):
        used[request.url.partition("?")[0]] = adapter.poolmanager.connection_pool_kw
        told = requests.Response()
        told.status_code, told.url, told.request = 200, request.url, request
        told.raw = io.BytesIO(b'{"data": [{"id": "llama-4"}]}')
        return told

    monkeypatch.setattr(HTTPAdapter, "send", answer)
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    release = f"{updater.RELEASE_DOWNLOAD_PREFIX}v9/Cagentic-Setup-9.exe"
    with contextlib.suppress(updater.UpdateError):  # to a Mac, a list without a Mac is no news
        updater.check(key=b"")
    with pytest.raises(updater.UpdateError):
        updater.download(updater.Update("9", release, "", 99, ""), lambda *_: None)
    model_hub._hf_get("/models/a/b-GGUF")
    model_hub._file_head("a/b-GGUF", "b.gguf")
    # Whether a service gives its list to anybody: it looked as if the key had been checked.
    office = {"providers": {"openai": {"base_url": "https://ai.office.test/v1", "api_key": "k"}}}
    assert providers.check_cloud(office, "openai").status == "listed"
    github.whose_token("ghp_x")  # it was saved without a word about whose it is
    assert set(used) == {
        f"{github.API}/user",
        updater.MANIFEST_URL,
        release,
        f"{model_hub.HF_API}/models/a/b-GGUF",
        "https://huggingface.co/a/b-GGUF/resolve/main/b.gguf",
        "https://ai.office.test/v1/models",
    }
    assert all(pool.get("ssl_context") is hang_up.trusted() for pool in used.values())
