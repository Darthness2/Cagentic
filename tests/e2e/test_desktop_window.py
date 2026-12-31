"""What the desktop shell adds to the page, driven in a real browser: the update card, the zoom
keys, and no way back out of the page.

The shell itself (pywebview) isn't here. It runs desktop_assets/update.js in the page and calls
into it, which this does the same way, with a stand-in for `pywebview.api` that notes each call.
"""

from __future__ import annotations

import os

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import desktop  # noqa: E402
from cagentic import gateway as gateway_module  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

from .test_browser_smoke import ScriptedClient  # noqa: E402

PORT = 18996


@pytest.fixture()
def pg(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")  # not the one this computer may run
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    agent = Agent(ScriptedClient(), "test-model", workspace, stream=True)
    gateway = Gateway(agent, {"gateway": {"port": PORT}}, port=PORT)
    assert gateway.start()
    exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
    try:
        with sync_api.sync_playwright() as p:
            browser = p.chromium.launch(executable_path=exe)
            page = browser.new_page(viewport={"width": 1000, "height": 666})
            errors: list[str] = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.add_init_script(
                "window.called = []; window.pywebview = {api: new Proxy({}, {get: (_, name) =>"
                " async (...args) => { called.push([name, ...args]); return 110; }})};"
            )
            page.goto(f"http://127.0.0.1:{gateway.port}/")
            page.wait_for_selector("#input:enabled")
            page.evaluate(desktop._asset_path("update.js").read_text(encoding="utf-8"))
            yield page
            browser.close()
            assert errors == []
    finally:
        gateway.stop()


def update_is(pg, step: str, **facts) -> None:
    state = {"current": "0.7.0", "can_install": True, "version": "0.8.0", "step": step, **facts}
    pg.evaluate("s => cagenticUpdate.render(s)", state)


def called(pg) -> list:
    return pg.evaluate("called.splice(0)")


def covered(pg, what: str) -> bool:
    """Whether one of the cards lies over any part of it."""
    return pg.evaluate(
        """what => {
            const card = document.querySelector('#cagentic-cards').getBoundingClientRect();
            const box = document.querySelector(what).getBoundingClientRect();
            return card.left < box.right && box.left < card.right
                && card.top < box.bottom && box.top < card.bottom;
        }""",
        what,
    )


def test_the_update_card_takes_nothings_place(pg):
    """It lay over the last chats in the sidebar. With that closed it lay over the message box, or
    where the sidebar's foot had been when it was drawn."""
    update_is(pg, "available")
    assert not covered(pg, "#sessionList") and not covered(pg, ".sidebar-foot")
    pg.set_viewport_size({"width": 1000, "height": 900})
    foot = pg.locator(".sidebar-foot").bounding_box()
    card = pg.locator("#cagentic-update").bounding_box()
    assert 0 <= foot["y"] - (card["y"] + card["height"]) <= 12
    pg.click("#closeSessionsBtn")
    sync_api.expect(pg.locator("body > #cagentic-cards")).to_be_visible()
    assert not covered(pg, "#input") and not covered(pg, ".hud-header")
    pg.click("#logsBtn")
    sync_api.expect(pg.locator(".sessions-panel #cagentic-update")).to_be_visible()
    update_is(pg, "available", later=True)
    sync_api.expect(pg.locator("#cagentic-update")).to_have_count(0)


def test_an_update_can_be_cancelled_and_the_right_thing_tried_again(pg):
    update_is(pg, "downloading", done=1, total=100)
    close = pg.locator("#cagentic-update .cu-close").element_handle()
    update_is(pg, "downloading", done=2, total=100)
    assert close.evaluate("x => x.isConnected"), "a click takes longer than a percent"
    assert pg.get_attribute("#cagentic-update .cu-bar", "aria-valuenow") == "2"
    close.click()
    assert called(pg) == [["cancel_update"]]
    update_is(pg, "waiting", reason="reply")
    pg.click("#cagentic-update .cu-close")
    assert called(pg) == [["cancel_update"]]
    said = "There isn't enough room on the disk for the update."
    update_is(pg, "error", doing="install", message=said)
    card = pg.locator("#cagentic-update")
    sync_api.expect(card).to_contain_text(said)
    assert ".." not in card.inner_text()
    pg.click("#cagentic-update .cu-primary")
    assert called(pg) == [["install_update"]]
    update_is(pg, "error", doing="check", message="GitHub can't be reached.")
    sync_api.expect(card).to_contain_text("Couldn’t check for updates")
    pg.click("#cagentic-update .cu-primary")
    assert called(pg) == [["check_for_updates"]]


def test_an_update_that_waits_says_for_what_and_need_not_wait(pg):
    """Behind a dev server it said "as soon as Cagentic has finished its reply", for ever."""
    card = pg.locator("#cagentic-update")
    pg.evaluate("openSettings('about')")
    for reason, words in (
        ("download", "your model has finished downloading"),
        ("reply", "Cagentic has finished its reply"),
        ("background", "what runs in the background has ended"),
        ("terminal", "you close Cagentic in your terminal"),
    ):
        update_is(pg, "waiting", reason=reason)
        sync_api.expect(card).to_contain_text(f"It installs as soon as {words}, then reopens here.")
        if reason != "terminal":  # only its owner can close that one
            sync_api.expect(pg.locator("#cu-settings")).to_contain_text(f"when {words}")
        assert pg.locator("#cagentic-update .cu-primary").count() == (reason != "terminal")
    update_is(pg, "waiting", reason="background")
    pg.evaluate("closeSettings()")
    pg.click("#cagentic-update .cu-primary:has-text('Restart now')")
    assert called(pg) == [["restart_now"]]


def test_settings_say_where_the_update_stands_after_remind_me_later(pg):
    update_is(pg, "available", later=True)
    pg.evaluate("openSettings('about')")
    row = pg.locator("#cu-settings")
    sync_api.expect(row).to_contain_text("Version 0.8.0 is available")
    pg.click("#cu-settings-btn")
    assert called(pg)[-1] == ["install_update"]
    update_is(pg, "downloading", done=5, total=100)
    sync_api.expect(row).to_contain_text("Downloading version 0.8.0")
    pg.click("#cu-settings-btn:has-text('Cancel')")
    assert called(pg) == [["cancel_update"]]


def test_settings_say_why_the_look_for_an_update_failed(pg):
    """The reason was only on the card, behind the dialog in which somebody had just asked."""
    pg.evaluate("openSettings('about')")
    row = pg.locator("#cu-settings")
    update_is(pg, "checking")
    usual = row.locator("small").inner_text()
    update_is(pg, "error", doing="check", message="GitHub can't be reached.")
    sync_api.expect(row).to_contain_text("Couldn’t check for updates")
    sync_api.expect(row.locator("small")).to_have_text("GitHub can't be reached.")
    update_is(pg, "current")
    sync_api.expect(row.locator("small")).to_have_text(usual)


def test_the_side_button_of_a_mouse_does_not_leave_the_app(pg):
    """It led back to the start screen, where "Starting…" stayed until the app was opened again."""
    app, script = pg.url, desktop._asset_path("update.js").read_text(encoding="utf-8")
    pg.goto("about:blank")
    pg.goto(app)
    mouse = pg.context.new_cdp_session(pg)

    def back() -> None:
        for kind in ("mousePressed", "mouseReleased"):
            event = {"type": kind, "x": 600, "y": 300, "button": "back", "clickCount": 1}
            mouse.send("Input.dispatchMouseEvent", event)
        pg.wait_for_timeout(500)

    pg.evaluate(script)
    back()
    assert pg.url == app
    pg.reload()  # without what the shell adds, to see that this browser goes back at all
    back()
    assert pg.url == "about:blank"


def test_the_zoom_keys_reach_the_window(pg):
    # The browser in the window on Windows has them switched off, with all of a browser's keys.
    pg.click("#input")
    for key, step in (("Control+Equal", 1), ("Control+Minus", -1), ("Control+0", 0)):
        pg.keyboard.press(key)
        assert called(pg) == [["zoom", step]]
        sync_api.expect(pg.locator("#appToast.show")).to_have_text("Zoom 110%")
    pg.keyboard.type("1-0=1")
    pg.keyboard.press("Control+Alt+0")  # AltGr writes a sign on many keyboards
    assert called(pg) == [] and pg.input_value("#input").startswith("1-0=1")


def test_the_zoom_keys_on_a_mac_are_with_cmd(pg):
    pg.add_init_script("Object.defineProperty(navigator, 'platform', {get: () => 'MacIntel'})")
    pg.reload()
    pg.wait_for_selector("#input:enabled")
    pg.evaluate(desktop._asset_path("update.js").read_text(encoding="utf-8"))
    pg.click("#input")
    for key, step in (("Meta+Equal", 1), ("Meta+Minus", -1), ("Meta+0", 0)):
        pg.keyboard.press(key)
        assert called(pg) == [["zoom", step]]
    pg.keyboard.press("Control+Minus")
    assert called(pg) == []


def test_the_top_row_is_the_title_bar_of_a_mac(pg):
    """The Mac app's window has no bar of its own: its three buttons sit in the page's top row."""
    left = "s => document.querySelector(s).getBoundingClientRect().left"
    pg.goto(pg.url + "?shell=desktop&bar=mac")
    pg.wait_for_selector("#input:enabled")
    script = desktop._asset_path("mac_bar.js").read_text(encoding="utf-8")
    for _ in range(2):  # it comes with every change
        pg.evaluate(script + "\ncagenticBar.room(78)")
    assert pg.evaluate(left, "#closeSessionsBtn") == 78
    pg.click("#closeSessionsBtn")
    pg.wait_for_timeout(500)  # the sidebar slides away
    assert pg.evaluate(left, "#logsBtn") == 78, "it stays where it was"
    assert pg.evaluate("called.filter(c => c[0] === 'drag_window').length") == 0

    def drag(x: float, y: float) -> list:
        pg.evaluate("called.length = 0")
        pg.mouse.move(x, y)
        pg.mouse.down()
        pg.mouse.move(x + 30, y + 20, steps=5)
        pg.mouse.up()
        pg.mouse.move(x, y, steps=3)
        return [name for name, *_ in pg.evaluate("called") if name == "drag_window"]

    assert drag(700, 20) == ["drag_window"]
    assert drag(98, 28) == [], "a button is a button"
    assert drag(700, 90) == [], "below the row is the chat"
    pg.mouse.dblclick(700, 20)
    assert "title_bar_double_click" in [name for name, *_ in pg.evaluate("called")]

    pg.evaluate("cagenticBar.room(0)")  # full screen
    assert pg.evaluate(left, "#logsBtn") == 16

    pg.set_viewport_size({"width": 760, "height": 520})  # the smallest window
    pg.evaluate("cagenticBar.room(78)")
    pg.evaluate("openSettings()")
    top = "document.querySelector('.st-card').getBoundingClientRect().top"
    assert pg.evaluate(top) >= 38, "Settings began under the buttons"
