"""What the browser tools tell the model, and what they make of the browser's answers.

The browser is a script here. The bridge is tested in test_browser_bridge.py, and the extension in
a real Chromium in tests/e2e/test_extension.py.
"""

from __future__ import annotations

import base64

import pytest

from cagentic.browser import NOT_CONNECTED, BrowserBridge
from cagentic.config import config_dir
from cagentic.state import AppState
from cagentic.tools import ToolContext, dispatch


class _Bridge(BrowserBridge):
    """Answers each action with what `answers` holds for it, and notes what was asked."""

    def __init__(self, **answers) -> None:
        super().__init__()
        self.answers = answers
        self.asked: list[tuple[str, dict]] = []

    def send(self, action, params=None, timeout=30.0):
        self.asked.append((action, params))
        answer = self.answers[action]
        if isinstance(answer, str):
            return {"ok": False, "error": answer}
        return {"ok": True, "result": answer}


class _Engine:
    sight: bool | None = None

    def sees_pictures(self, model: str = "") -> bool | None:
        return self.sight

    def context_window(self, ask: bool = True) -> int:
        return 8000


@pytest.fixture
def use(tmp_path):
    """use(bridge)(tool, **args): run a tool with that browser, in an empty working folder."""

    def with_browser(bridge):
        state = AppState(workspace=tmp_path, home=tmp_path)
        state.update(browser=bridge)
        ctx = ToolContext(tmp_path, state=state, engine=_Engine())

        def run(name, **args):
            return dispatch(name, args, ctx)

        run.ctx = ctx
        return run

    return with_browser


PROSE = "The harbour of Lindau was built in 1856, and since then its lion looks out over the lake. "


def _page(body: str, **more) -> dict:
    return {
        "tab": 7,
        "title": "Harbour",
        "url": "https://lindau.example/harbour",
        "kind": "text/html",
        "html": f"<title>Harbour</title><body>{body}</body>",
        "frames": [],
        **more,
    }


def test_a_page_in_the_browser_reads_like_one_from_the_web(use):
    """It was all of the page's text with its middle cut out, so mostly menus."""
    menu = "<nav>" + "<a href='/x'>Menu entry</a> " * 50 + "</nav>"
    article = "<article>" + f"<p>{PROSE * 3}</p>" * 60 + "</article>"
    run = use(_Bridge(read=_page(menu + article)))
    first = run("browser_read")
    assert first.startswith("Harbour\nhttps://lindau.example/harbour\n\nThe harbour of Lindau")
    assert "Menu entry" not in first
    assert "[Part 1 of 2; part=2 reads on." in first
    assert len(first) < 9000, "it fits into the small window of the model"
    assert run("browser_read", part=2).endswith("[Part 2 of 2, the end.]")
    assert "Menu entry" in run("browser_read", view="everything")


def test_the_page_inside_a_frame_is_read_too(use):
    frame = {"url": "https://mail.example/letter", "html": "<p>Dear Mete, the parcel is here.</p>"}
    said = use(_Bridge(read=_page("<p>Mail</p>", frames=[frame])))("browser_read")
    assert "Mail" in said and "Dear Mete, the parcel is here." in said


def test_a_pdf_in_the_browser_leads_to_the_tool_that_reads_it(use):
    said = use(_Bridge(read=_page("", kind="application/pdf")))("browser_read")
    assert said.startswith("ERROR: this tab shows a PDF, which web_fetch can read")


def test_a_reply_stays_in_the_tab_it_works_in(use):
    """Without a tab_id it was the tab in front, so when the person looked at another page
    meanwhile, the next click landed there."""
    bridge = _Bridge(open={"tab": 7, "url": "https://a.example/", "title": "A"}, read=_page("Hi"))
    run = use(bridge)
    run("browser_read")
    assert "last_tab" not in bridge.asked[-1][1], "a reply begins with the page they look at"
    bridge.answers["click"] = {"tab": 9, "new_tab": True, "url": "https://b.example/", "title": "B"}
    run("browser_open", url="a.example")
    run("browser_click", text="B")
    assert bridge.asked[-1][1]["last_tab"] == 7
    run("browser_read")
    assert bridge.asked[-1][1]["last_tab"] == 9, "the click opened that one"

    run.ctx.state.update(turn_index=run.ctx.state.turn_index + 1)
    run("browser_read")
    assert "last_tab" not in bridge.asked[-1][1], "with their next message, it is their page again"


def test_a_click_says_where_it_led(use):
    done = {"tab": 7, "clicked": 'a "Next"', "url": "https://a.example/2", "title": "Page 2"}
    run = use(_Bridge(click={**done, "same": 3}))
    said = run("browser_click", text="Next")
    assert said == (
        'OK: clicked a "Next" (3 here are called that, this was the first). '
        'The page is now "Page 2", https://a.example/2'
    )


def test_a_search_box_can_be_sent_off(use):
    """There was no way to press Enter, and many search boxes have no button."""
    bridge = _Bridge(fill={"tab": 7, "filled": '"Search"', "url": "https://a.example/?q=x"})
    said = use(bridge)("browser_fill", selector="Search", value="x", submit=True)
    assert bridge.asked[0][1]["submit"] is True
    assert said.startswith('OK: filled "Search" and pressed Enter. The page is now')


def test_an_address_without_https_opens(use):
    """Chrome took it for a page of the extension."""
    bridge = _Bridge(open={"tab": 7, "url": "https://example.com/", "title": "Example"})
    assert use(bridge)("browser_open", url="example.com").startswith('OK: opened "Example"')
    assert bridge.asked[0][1]["url"] == "https://example.com"


def test_without_a_browser_the_model_can_say_how_to_connect_one(use):
    said = use(_Bridge(read=NOT_CONNECTED))("browser_read")
    assert "Settings > Tools > Browser" in said and "/browser" in said
    assert "None" not in said


def test_a_model_that_sees_nothing_gets_no_screenshot(use):
    """It read that a picture was attached, and described one."""
    picture = base64.b64encode(b"\x89PNG").decode()
    run = use(_Bridge(screenshot={"tab": 7, "data": picture, "width": 1000, "height": 700}))
    run.ctx.engine.sight = False
    assert run("browser_screenshot").startswith("ERROR: this model can't see pictures")
    assert run.ctx.pending_images == []

    run.ctx.engine.sight = True
    said = run("browser_screenshot")
    assert "1000 × 700 pixels" in said
    assert run.ctx.pending_images == [picture]
    assert len(list((config_dir() / "screenshots").glob("shot-*.png"))) == 1


def _file(name: str = "", kind: str = "text/csv", url: str = "https://a.example/x", data=b"a,b"):
    return {
        "url": url,
        "contentType": kind,
        "disposition": name,
        "data": base64.b64encode(data).decode(),
    }


def test_a_downloaded_file_can_be_read(use, tmp_path):
    """It went into the settings folder, which read_file refuses to open."""
    bridge = _Bridge(
        download=_file("attachment; filename=\"x.csv\"; filename*=UTF-8''M%C3%A4rz.csv")
    )
    run = use(bridge)
    assert run("browser_download", url="https://a.example/x").startswith("OK: saved as downloads/M")
    assert "a,b" in run("read_file", path="downloads/März.csv")
    assert bridge.asked[0][1]["credentials"] is True, "signed in as the person is"

    run("browser_download", url="https://a.example/x")
    assert sorted(p.name for p in (tmp_path / "downloads").iterdir()) == [
        "März (2).csv",
        "März.csv",
    ], "the first one is still there"
    run("browser_download", url="https://a.example/x", path="mine")
    assert (tmp_path / "mine" / "März.csv").is_file()


@pytest.mark.parametrize(
    "found, name",
    [
        (_file(url="https://a.example/files/report%202026.pdf?x=1"), "report 2026.pdf"),
        (_file(url="https://a.example/", kind="application/pdf"), "download.pdf"),
        (_file('attachment; filename="..\\..\\evil.csv"'), "evil.csv"),
        (_file("attachment; filename=../../evil.csv"), "evil.csv"),
        (_file('attachment; filename="a:b?.csv"'), "a_b_.csv"),
        (_file("attachment; filename=con.csv"), "_con.csv"),
    ],
)
def test_a_download_is_named_as_the_site_names_it(use, tmp_path, found, name):
    use(_Bridge(download=found))("browser_download", url="https://a.example/x")
    assert [p.name for p in (tmp_path / "downloads").iterdir()] == [name]


def test_the_sign_in_page_is_not_the_file(use, tmp_path):
    """It was saved under the file's name, as if the download had worked."""
    page = _file(kind="text/html", url="https://a.example/login", data=b"<title>Sign in</title>")
    said = use(_Bridge(download=page))("browser_download", url="https://a.example/bill.pdf")
    assert said.startswith('ERROR: the site answered with a web page, "Sign in"')
    assert not (tmp_path / "downloads").exists()


def test_the_approval_says_on_which_page_it_happens(use, monkeypatch):
    """ "Click: Send" was all there was to say yes to. Which site it was on, it didn't say."""
    from cagentic.permissions import describe_request

    tabs = [
        {"id": 7, "title": "Bank", "url": "https://bank.example/pay", "active": False},
        {"id": 9, "title": "News", "url": "https://news.example/", "active": True},
    ]
    bridge = _Bridge(tabs=tabs, open={"tab": 7, "url": "https://bank.example/pay", "title": "Bank"})
    monkeypatch.setattr(bridge, "is_connected", lambda: True)
    run = use(bridge)
    state = run.ctx.state

    def asked(name, **args):
        return describe_request(name, args, state).splitlines()

    assert asked("browser_click", text="Send") == ["on: https://news.example/ (News)", "Send"]
    run("browser_open", url="bank.example/pay")
    assert asked("browser_click", text="Send")[0] == "on: https://bank.example/pay (Bank)"
    assert asked("browser_eval", code="1", tab_id=9)[0] == "on: https://news.example/ (News)"
    tabs[0]["url"] = "https://elsewhere.example/"  # it has gone on by itself
    assert asked("browser_click", text="Send")[0] == "on: https://elsewhere.example/ (Bank)"
    state.update(turn_index=state.turn_index + 1)
    assert asked("browser_click", text="Send")[0] == "on: https://news.example/ (News)"

    monkeypatch.setattr(bridge, "is_connected", lambda: False)
    assert asked("browser_click", text="Send") == ["Send"], "without Chrome nothing is waited for"
