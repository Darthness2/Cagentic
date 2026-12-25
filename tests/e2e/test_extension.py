"""The Chrome extension in a real Chromium, asked by the real tools.

Nothing else runs its code: a renamed element, a changed Chrome API or a mistake in a script that
is put into a page could ship with a green suite. A small website stands in for the web, under
several names, because the extension treats what comes from another site differently.
"""

from __future__ import annotations

import http.server
import os
import socket
import threading
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.browser import BrowserBridge, extension_folder  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402
from cagentic.state import AppState  # noqa: E402
from cagentic.tools import ToolContext, dispatch  # noqa: E402

STORY = "The harbour of Lindau was built in 1856, and since then its lion looks out over the lake. "
PAGES = {
    "/": "<title>Home</title><h1>Home</h1><p>Welcome.</p>",
    "/story": "<title>Story</title><nav style='display:none'>Hidden menu</nav><h1>The harbour</h1>"
    + f"<p>{STORY}</p>" * 900,
    "/shop": """<title>Shop</title><a href='/story' target=_blank>Next stories</a>
        <button onclick="document.title='bought'">Next</button> <button disabled>Pay</button>
        <button onclick="alert('hello')">Greet</button>
        <div style='display:none'><button>Secret</button></div>""",
    "/form": """<title>Form</title><form onsubmit="document.title='for '+this.q.value;return false">
        <input name=q placeholder='Search the shop'><label>Size
        <select name=size><option value=s>Small<option value=l>Large</select></label>
        <input type=password aria-label='Your word'></form>
        <div contenteditable aria-label=Message>old</div>""",
    "/framed": "<title>Mail</title><p>Inbox</p><iframe src='http://other.test:{port}/form' "
    "width=900 height=500></iframe>",
    "/spots": """<title>Spots</title><body style='margin:0;background:#fff'>
        <button style='position:absolute;left:700px;top:400px;width:60px;height:30px'
        onclick="document.title='hit'">Spot</button>""",
    "/login": "<title>Signed in</title>",
}


class _Site(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.partition("?")[0]
        kind, cookie = "text/html; charset=utf-8", ""
        if path == "/slow":
            time.sleep(1.5)
        if path == "/bill.csv":
            known = "who=ada" in (self.headers.get("Cookie") or "")
            kind, body = ("text/csv", "a,b") if known else (kind, "<title>Sign in</title>")
        else:
            body = PAGES.get(path, f"<title>{path[1:]}</title><p>This is {path}</p>")
            body = "<!DOCTYPE html>" + body.replace("{port}", str(self.server.server_address[1]))
            cookie = "who=ada; Path=/; SameSite=Lax" if path == "/login" else ""
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def chrome(tmp_path_factory):
    """A Chromium with the extension, loaded from where Cagentic puts it and never set up by hand."""
    home = tmp_path_factory.mktemp("home")
    before = os.environ.get("XDG_CONFIG_HOME")
    os.environ["XDG_CONFIG_HOME"] = str(home)
    bridge = BrowserBridge(port=_free_port())
    assert bridge.start(), bridge.error
    assert bridge.place_extension() == extension_folder()
    site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=site.serve_forever, daemon=True).start()
    binary = os.environ.get("CAGENTIC_E2E_CHROMIUM")
    launch = {"executable_path": binary} if binary else {"channel": "chromium"}
    try:
        with sync_api.sync_playwright() as p:
            try:
                context = p.chromium.launch_persistent_context(
                    str(home / "profile"),
                    headless=True,
                    no_viewport=True,
                    # The headless browser Playwright starts by itself has no extensions.
                    ignore_default_args=["--headless", "--disable-extensions"],
                    args=[
                        "--headless=new",
                        f"--load-extension={extension_folder()}",
                        f"--disable-extensions-except={extension_folder()}",
                        "--host-resolver-rules=MAP *.test 127.0.0.1",
                        "--no-proxy-server",
                        "--window-size=1000,800",
                        # As on a display that is set to 150 %.
                        "--force-device-scale-factor=1.5",
                    ],
                    **launch,
                )
            except sync_api.Error as exc:
                pytest.skip(f"no Chromium that loads extensions: {exc}")
            until = time.monotonic() + 20
            while not bridge.is_connected() and time.monotonic() < until:
                time.sleep(0.05)
            assert bridge.is_connected(), "the extension connects by itself"
            context.bridge = bridge
            context.site = f"http://site.test:{site.server_address[1]}"
            yield context
            context.close()
    finally:
        bridge.stop()
        site.shutdown()
        site.server_close()
        if before is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = before


class _Engine:
    def sees_pictures(self, model: str = "") -> bool:
        return True

    def context_window(self, ask: bool = True) -> int:
        return 8000


@pytest.fixture
def use(chrome, tmp_path):
    """use(tool, **args), as the model calls it. "/x" in an address is a page of the site."""
    state = AppState(workspace=tmp_path, home=tmp_path)
    state.update(browser=chrome.bridge)
    engine = _Engine()

    def run(name, **args):
        if str(args.get("url", "")).startswith("/"):
            args["url"] = chrome.site + args["url"]
        run.ctx = ToolContext(tmp_path, state=state, engine=engine)
        return dispatch(name, args, run.ctx)

    run.next_message = lambda: state.update(turn_index=state.turn_index + 1)
    return run


def _tabs(use) -> list[str]:
    return use("browser_tabs").splitlines()[1:]


def test_a_long_page_is_read_in_parts(use):
    assert use("browser_open", url="/story").startswith('OK: opened "Story" in tab ')
    first = use("browser_read")
    assert "# The harbour\n\nThe harbour of Lindau" in first
    assert "Hidden menu" not in first
    assert "[Part 1 of " in first and "part=2 reads on" in first
    assert "Lindau" in use("browser_read", part=2)


def test_a_slow_page_is_waited_for(use):
    """Reading right after a step to another page gave the page before it."""
    use("browser_open", url="/")
    assert use("browser_navigate", url="/slow") == f'OK. The page is now "slow", {_site(use)}/slow'
    assert "This is /slow" in use("browser_read")


def _site(use) -> str:
    return use("browser_eval", code="location.origin").removeprefix("OK: ")


def test_a_click_finds_the_button_that_says_it(use):
    """The first thing that had the word in it was clicked: here "Next stories"."""
    use("browser_open", url="/shop")
    assert 'OK: clicked button "Next". The page is now "bought"' in use(
        "browser_click", text="next"
    )
    assert "greyed out" in use("browser_click", text="Pay")
    said = use("browser_click", text="Secret")
    assert said.startswith('ERROR: there is no "Secret" to click on this page. What there is: ')
    assert "Next stories · Next · Pay" in said


def test_a_link_that_opens_a_tab_leads_there(use):
    use("browser_open", url="/shop")
    assert "It opened a new tab, " in use("browser_click", text="Next stories")
    assert "Lindau" in use("browser_read"), "the reply goes on in the new one"


def test_fields_are_found_by_what_they_are_called(use):
    use("browser_open", url="/form")
    assert use("browser_links") == 'Fields: "Search the shop" · "Size" · "Your word" · "Message"'
    assert use("browser_fill", selector="Size", value="large") == 'OK: filled "Size"'
    assert use("browser_fill", selector="Message", value="new") == 'OK: filled "Message"'
    said = use("browser_fill", selector="search", value="red shoes", submit=True)
    assert 'and pressed Enter. The page is now "for red shoes"' in said
    code = "[document.forms[0].size.value, document.querySelector('[contenteditable]').innerText]"
    assert use("browser_eval", code=code + ".join(' ')") == "OK: l new"
    assert "refused" in use("browser_fill", selector="Your word", value="1234")
    said = use("browser_fill", selector="Address", value="x")
    assert said.startswith(
        'ERROR: there is no field "Address" on this page. What there is: "Search'
    )


def test_a_page_in_a_frame_can_be_read_and_filled(use):
    use("browser_open", url="/framed")
    time.sleep(0.3)
    assert "/form]" in use("browser_read")
    assert use("browser_fill", selector="Search the shop", value="x").startswith("OK")


def test_a_place_on_the_screenshot_is_the_place_that_is_clicked(use):
    """On a display set to 150 % the picture was larger than the page, and clicks went beside."""
    use("browser_open", url="/spots")
    said = use("browser_screenshot")
    assert "this is what the tab shows, 1000 × " in said
    assert len(use.ctx.pending_images) == 1
    assert '"Spot" at (730, 415). The page is now "hit"' in use("browser_click_at", x=730, y=415)


def test_a_file_behind_a_sign_in_comes_down(use, tmp_path):
    use("browser_open", url="/login")
    said = use("browser_download", url="/bill.csv")
    assert said.startswith("OK: saved as downloads/bill.csv")
    assert (tmp_path / "downloads" / "bill.csv").read_text() == "a,b"
    assert "blocked loopback" in use("browser_download", url="http://127.0.0.1/x")


def test_the_users_own_tabs_stay_where_they_are(use, chrome):
    """Every tab that was read was moved into Cagentic's group."""
    use("browser_open", url="/")
    page = chrome.new_page()
    page.goto(chrome.site + "/theirs")
    page.bring_to_front()
    use.next_message()
    assert "This is /theirs" in use("browser_read"), "the page in front"
    worker = chrome.service_workers[0]
    groups = worker.evaluate(
        "async () => (await chrome.tabs.query({})).filter((t) => t.title === 'theirs')"
        ".map((t) => t.groupId)"
    )
    assert groups == [-1]


@pytest.fixture
def popup(chrome):
    """The popup, over a page of www.bank.test."""
    page = chrome.new_page()
    page.add_init_script(
        "chrome.tabs.query = async () => [{ url: 'https://www.bank.test/accounts' }]"
    )
    page.goto(chrome.service_workers[0].url.replace("background.js", "popup.html"))
    yield page
    page.close()


def test_the_popup_says_that_it_is_connected(chrome, popup):
    """It asked for a key to be pasted, while the extension had found it by itself."""
    sync_api.expect(popup.locator("#statusText")).to_have_text("Connected")
    assert not popup.locator("#pairing").is_visible()
    chrome.bridge.use("another browser")
    chrome.bridge._polls["another browser"] = 1
    try:
        popup.click("#useHere")
        sync_api.expect(popup.locator("#statusText")).to_have_text("Connected")
        assert chrome.bridge.send("tabs")["ok"], "and commands come here again"
    finally:
        chrome.bridge._polls["another browser"] = 0


def test_a_site_blocked_in_the_popup_stays_closed(use, chrome, popup):
    """www.bank.test alone was blocked, and login.bank.test wasn't."""
    popup.click("text=Block this site")
    sync_api.expect(popup.locator("#sites")).to_contain_text("bank.test")
    try:
        assert "is blocked" in use("browser_open", url="https://login.bank.test/")
        popup.click("text=Unblock this site")
        sync_api.expect(popup.locator("#sites")).to_have_text("Cagentic can use every site.")
        popup.click("text=Only allow this site")
        sync_api.expect(popup.locator("#sites")).to_contain_text("sites with a tick")
        assert "blocked" in use("browser_open", url="/")
    finally:
        chrome.bridge.set_site_rules({})


class _Client:
    def __init__(self) -> None:
        self.asked = ""

    def list_models(self) -> list[dict]:
        return [{"name": "test-model"}]

    def chat(self, model=None, messages=(), **_) -> dict:
        return {"message": {"role": "assistant", "content": "Lindau"}, "content": "Lindau"}

    def chat_stream_assembled(self, model=None, messages=(), **_):
        self.asked = str(messages[-1].get("content"))
        yield "delta", "It is about a lion."
        yield "done", {"message": {"role": "assistant", "content": "It is about a lion."}}


def test_the_side_panel_shows_the_chat_and_adds_the_page(chrome, tmp_path, monkeypatch):
    """The panel stayed empty, because the page of the app let nobody show it, and "Add page" was
    refused. It also took port 8700 for granted."""
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(tmp_path))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    client, port = _Client(), _free_port()
    app = Gateway(Agent(client, "test-model", tmp_path, stream=True), {}, port=port)
    assert app.start()
    chrome.bridge.page_is_at(app.port)
    panel = chrome.new_page()
    # The panel belongs to the window with the page. As a tab it would be the page in front itself.
    panel.add_init_script(
        "const all = chrome.tabs && chrome.tabs.query;"
        "if (all) chrome.tabs.query = async () => (await all({})).filter((t) => t.title === 'Story')"
    )
    try:
        story = chrome.new_page()
        story.goto(chrome.site + "/story")
        panel.goto(chrome.service_workers[0].url.replace("background.js", "sidepanel.html"))
        chat = panel.frame_locator("#frame")
        chat.locator("#input").fill("What is this about?")
        panel.click("#ctxBtn")
        sync_api.expect(chat.locator(".attach-chip .ac-name")).to_have_text("Story.md")
        sync_api.expect(chat.locator(".attach-chip")).not_to_contain_text("adding")
        chat.locator("#input").press("Enter")
        sync_api.expect(chat.locator("#log")).to_contain_text("It is about a lion.")
        assert "its lion looks out over the lake" in client.asked
        assert "Hidden menu" not in client.asked
    finally:
        panel.close()
        app.stop()


def test_a_terminal_borrows_the_browser_from_the_app(use, chrome):
    terminal = BrowserBridge(port=chrome.bridge.port)
    assert terminal.start(), terminal.error
    try:
        begun = time.monotonic()
        assert terminal.send("tabs")["ok"]
        assert use("browser_tabs").startswith("Open tabs")
        assert terminal.send("tabs")["ok"]
        assert time.monotonic() - begun < 5
    finally:
        terminal.stop()
    until = time.monotonic() + 10
    while not chrome.bridge.is_connected() and time.monotonic() < until:
        time.sleep(0.05)
    assert chrome.bridge.is_connected(), "it goes back by itself"


def test_what_cannot_be_reached_says_so(use):
    assert "the site can't be reached" in use("browser_open", url="http://127.0.0.1:1/")
    use("browser_navigate", url="chrome://version")
    assert use("browser_read").startswith("ERROR:")
    assert "browser_tabs lists the ones that are open" in use("browser_read", tab_id=1)


def test_a_message_box_does_not_hold_everything_up(use, chrome):
    chrome.on("dialog", lambda box: None)  # nobody closes it
    use("browser_open", url="/shop")
    begun = time.monotonic()
    assert use("browser_click", text="Greet").startswith("OK")
    assert "only the user can close" in use("browser_read")
    assert time.monotonic() - begun < 20
