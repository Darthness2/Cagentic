"""The bell, driven in a real browser: what waits for the person can be seen and answered.

A due reminder was a message of the system, gone after five seconds. Whoever wasn't looking never
heard of it, and there was nothing to press for whoever was.
"""

from __future__ import annotations

import os
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import personal_os, reminders  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

from .test_browser_smoke import ScriptedClient  # noqa: E402
from .test_settings_page import until  # noqa: E402

PORT = 18991


@pytest.fixture()
def gw(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    agent = Agent(ScriptedClient(), "test-model", workspace, stream=True)
    quiet = {"gateway": {"port": PORT}, "proactive": {"desktop_notifications": False}}
    gateway = Gateway(agent, quiet, port=PORT)
    assert gateway.start()
    try:
        yield gateway
    finally:
        gateway.stop()


@pytest.fixture()
def pg(gw):
    exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
    with sync_api.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        page = browser.new_page()
        page.goto(f"http://127.0.0.1:{gw.port}/")
        page.wait_for_selector("#input")
        until(lambda: page.evaluate("state.bootReady"))
        yield page
        browser.close()


def test_the_bell_is_there_while_something_waits(gw, pg):
    assert not pg.is_visible("#noticeBtn")
    reminders.add("Call the dentist", due_at=time.time() + 1)
    reminders.add("Pay <b>rent</b>", due_at=time.time() + 1)
    personal_os.create_event("Team meeting", start_at=time.time() + 600)
    pg.evaluate("lookAtNotices()")
    until(lambda: pg.inner_text("#noticeCount") == "3", 8)
    # The system says nothing when that is switched off, so the page does.
    pg.wait_for_selector("#appToast.show", timeout=3000)
    pg.click("#appToast .toast-act")
    assert pg.is_visible("#noticePanel")
    until(lambda: pg.inner_text("#noticeCount") == "")
    assert "Pay <b>rent</b>" in pg.inner_text("#noticePanel")
    pg.click(".notice:has-text('dentist') [data-act='done']")
    until(lambda: pg.locator(".notice").count() == 2)
    pg.click(".notice:has-text('rent') [data-until='in 1 hour']")
    pg.wait_for_selector("#appToast.show:has-text('It rings again')", timeout=3000)
    assert [(r.text, r.status) for r in reminders.list_all()] == [("Pay <b>rent</b>", "snoozed")]
    pg.click(".notice:has-text('meeting') [data-act='dismiss']")
    until(lambda: not pg.is_visible("#noticeBtn"))
    # Nothing is left to press, so the keyboard is back where one types.
    assert pg.evaluate("document.activeElement.id") == "input"


def test_a_notice_answered_elsewhere_is_gone_here(gw, pg):
    kept = reminders.add("Call the dentist", due_at=time.time() - 5)
    pg.evaluate("lookAtNotices()")
    until(lambda: pg.is_visible("#noticeBtn"))
    pg.click("#noticeBtn")
    pg.keyboard.press("Escape")
    assert not pg.is_visible("#noticePanel")
    assert pg.evaluate("document.activeElement.id") == "noticeBtn"
    reminders.done(kept.id)
    pg.evaluate("lookAtNotices()")
    until(lambda: not pg.is_visible("#noticeBtn"))
