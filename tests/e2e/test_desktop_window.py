"""What the desktop shell adds to the page, driven in a real browser: the update card so far.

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
                " (...args) => { called.push([name, ...args]); }})};"
            )
            page.goto(f"http://127.0.0.1:{gateway.port}/")
            page.wait_for_selector("#input")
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


def test_settings_say_where_the_update_stands_after_remind_me_later(pg):
    update_is(pg, "available", later=True)
    pg.evaluate("openSettings('about')")
    row = pg.locator("#cu-settings")
    sync_api.expect(row).to_contain_text("0.8.0 is available")
    pg.click("#cu-settings-btn")
    assert called(pg)[-1] == ["install_update"]
    update_is(pg, "downloading", done=5, total=100)
    sync_api.expect(row).to_contain_text("downloading 0.8.0")
    pg.click("#cu-settings-btn:has-text('Cancel')")
    assert called(pg) == [["cancel_update"]]
