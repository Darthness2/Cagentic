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
from cagentic import personal_os, proactive, reminders, routines  # noqa: E402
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
        page.wait_for_selector("#input:enabled")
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


def test_what_the_system_did_not_show_is_said_by_the_page(gw, pg):
    """The app's window in front: the system keeps quiet then, and the page has to know that. One
    that fell due while Cagentic was closed was a number at the bell and nothing more."""
    monitor, shown = gw.proactive_monitor, []
    monitor.desktop_notifications, monitor.announce = True, shown.extend
    looking = [False]
    monitor.in_front = lambda: looking[0]
    toast = pg.locator("#appToast.show")

    def due(what: str) -> None:
        reminders.add(what, due_at=time.time() - 1)
        until(lambda: any(n["title"] == what for n in proactive.board()["items"]))
        pg.evaluate("lookAtNotices()")

    due("Call the dentist")
    until(lambda: pg.inner_text("#noticeCount") == "1")
    assert [item["title"] for item in shown] == ["Call the dentist"] and toast.count() == 0
    looking[0] = True
    due("Pay the rent")
    sync_api.expect(toast).to_contain_text("Pay the rent")
    assert len(shown) == 1
    pg.reload()  # the app starts, and that is waiting
    sync_api.expect(toast).to_contain_text("Pay the rent")
    pg.click("#appToast .toast-act")
    until(lambda: pg.inner_text("#noticeCount") == "")
    pg.reload()
    until(lambda: pg.evaluate("notices.seen !== null"))
    assert toast.count() == 0


def test_a_reply_that_somebody_sees_in_a_browser_is_not_said_on_the_desktop(gw, pg, monkeypatch):
    """The system says that a long reply is done while Cagentic's own window isn't in front. The one
    of a browser can be, or Chrome's side panel, and only the page in there knows."""
    monkeypatch.setattr(gateway_module, "LONG_REPLY", 0)

    def ask() -> None:
        before = gw.reply_in("")
        pg.fill("#input", "hello")
        pg.keyboard.press("Enter")
        until(lambda: gw.reply_in("") not in (None, before) and gw.reply_in("").notice)

    ask()
    until(lambda: not gw.unnoticed())
    pg.evaluate("document.hasFocus=()=>false")
    ask()
    time.sleep(0.5)
    (news,) = gw.unnoticed().values()
    assert news["title"].endswith("is answered") and news["body"]
    pg.evaluate("document.hasFocus=()=>true; window.dispatchEvent(new Event('focus'))")
    until(lambda: not gw.unnoticed())


def test_a_notice_answered_elsewhere_is_gone_here(gw, pg):
    kept = reminders.add("Call the dentist", due_at=time.time() - 5)
    until(lambda: proactive.board()["items"])
    pg.evaluate("lookAtNotices()")
    until(lambda: pg.is_visible("#noticeBtn"))
    pg.click("#noticeBtn")
    pg.keyboard.press("Escape")
    assert not pg.is_visible("#noticePanel")
    assert pg.evaluate("document.activeElement.id") == "noticeBtn"
    reminders.done(kept.id)
    pg.evaluate("lookAtNotices()")
    until(lambda: not pg.is_visible("#noticeBtn"))


def test_reminders_and_routines_can_be_seen_run_and_stopped_in_settings(gw, pg):
    """Both are made in a chat. To see what was planned, or to stop it, one had to ask there too."""
    reminders.add_said("Take the pills", "every day at 9")
    plan = routines.create_routine("Morning plan", prompt="Say hello", schedule_time="8:00")
    pg.evaluate("openSettings('notifications')")
    row = pg.locator("#stRoutines .st-mem-row")
    until(lambda: "Not run yet" in row.inner_text())
    assert "Every day at 08:00 · next " in row.inner_text()
    assert "Every day at 09:00, next " in pg.inner_text("#stReminders")

    row.locator(".toggle").click()
    until(lambda: "Every day at 08:00 · off" in row.inner_text())
    assert routines.get_routine(plan["id"])["enabled"] is False
    # "Run now" is for one that is off, too.
    row.locator("[data-act='run']").click()
    until(lambda: "Last run today at " in row.inner_text(), 8)
    row.locator("[data-act='open']").click()
    pg.wait_for_selector("#log >> text=This ran by itself", timeout=5000)
    assert "Say hello" in pg.inner_text("#log")
    # The bell has it as well, and goes when it was opened there.
    pg.evaluate("lookAtNotices()")
    until(lambda: pg.is_visible("#noticeBtn"))
    pg.click("#noticeBtn")
    pg.click(".notice [data-act='open']")
    until(lambda: not pg.is_visible("#noticeBtn"))

    pg.evaluate("openSettings('notifications')")
    for box, deleted in (
        ("#stReminders", reminders.list_all),
        ("#stRoutines", routines.list_routines),
    ):
        pg.locator(f"{box} [data-act='delete']").click()
        pg.click("#confirmOk")
        until(lambda gone=deleted: gone() == [])
        until(
            lambda where=box: (
                "Ask for one in a chat" in pg.inner_text(where) or "turn on" in pg.inner_text(where)
            )
        )


def test_a_routine_that_failed_says_why_and_can_be_tried_again(gw, pg):
    plan = routines.create_routine("Morning plan", prompt="Say hello", schedule_time="8:00")
    gw.agent.engine.client.fail = RuntimeError("the graphics card is on fire")
    pg.evaluate("openSettings('notifications')")
    row = pg.locator("#stRoutines .st-mem-row")
    until(lambda: row.count() == 1)
    row.locator("[data-act='run']").click()
    until(lambda: "It didn't run today at " in row.inner_text(), 8)
    pg.evaluate("closeSettings()")
    pg.evaluate("lookAtNotices()")
    until(lambda: pg.is_visible("#noticeBtn"))
    pg.click("#noticeBtn")
    assert "This didn't run." in pg.inner_text("#noticePanel")
    gw.agent.engine.client.fail = None
    pg.click(".notice [data-act='again']")
    until(lambda: routines.get_routine(plan["id"])["last_output"] != "", 8)
    pg.evaluate("lookAtNotices()")
    until(lambda: "This didn't run." not in pg.inner_text("#noticePanel"))
