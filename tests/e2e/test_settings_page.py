"""Settings, driven in a real browser: what the controls do between a click and "Saved".

The gateway's side of a setting is covered by tests/test_settings_system.py. These are the
faults only the page can have: a slow answer undoing a newer change, focus lost after a
save, text thrown away because saving failed.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import memory, skills  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

from .test_browser_smoke import ScriptedClient, send  # noqa: E402

PORT = 18985


@pytest.fixture()
def gw(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(workspace))
    agent = Agent(ScriptedClient(), "test-model", workspace, stream=True)
    gateway = Gateway(agent, {"gateway": {"port": PORT}}, port=PORT)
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


def until(check, seconds: float = 5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("it never happened")


def test_a_slow_answer_does_not_undo_a_newer_change(gw, pg, monkeypatch):
    # Two switches flipped in a row: the first save's answer came last, was from before the
    # second change, and flipped that switch back on screen although it was saved.
    real, calls = gw.update_settings, []

    def slow_first(data):
        calls.append(data)
        first, answer = len(calls) == 1, real(data)
        if first:
            time.sleep(0.8)
        return answer

    monkeypatch.setattr(gw, "update_settings", slow_first)
    pg.evaluate("openSettings('tools')")
    time.sleep(0.3)
    before = pg.is_checked("#tg-git"), pg.is_checked("#tg-shell")
    pg.eval_on_selector("#tg-git", "e=>e.click()")
    time.sleep(0.15)
    pg.eval_on_selector("#tg-shell", "e=>e.click()")
    time.sleep(1.6)
    assert (pg.is_checked("#tg-git"), pg.is_checked("#tg-shell")) == (not before[0], not before[1])


def test_the_keyboard_stays_on_the_switch_it_just_used(pg):
    # The list was drawn again after every save, so focus fell to the page behind the dialog.
    pg.evaluate("openSettings('tools')")
    pg.focus("#tg-web")
    pg.keyboard.press("Space")
    pg.wait_for_selector("#settingsStatus:has-text('Saved')", timeout=5000)
    assert pg.evaluate("document.activeElement.id") == "tg-web"
    # Shift+Tab from the first control wraps to the last one instead of leaving the dialog.
    pg.focus("#stTab-tools")
    pg.keyboard.press("Shift+Tab")
    assert pg.evaluate("$('#settingsModal').contains(document.activeElement)")


def test_selecting_text_and_letting_go_outside_keeps_settings_open(pg):
    pg.evaluate("openSettings('general')")
    box = pg.locator("#setName").bounding_box()
    pg.mouse.move(box["x"] + box["width"] - 6, box["y"] + box["height"] / 2)
    pg.mouse.down()
    pg.mouse.move(8, 300)
    pg.mouse.up()
    assert pg.is_visible("#settingsModal")
    pg.mouse.click(8, 300)
    until(lambda: pg.is_hidden("#settingsModal"))


def test_instructions_that_could_not_be_saved_are_kept(gw, pg):
    pg.evaluate("openSettings('personalization')")
    time.sleep(0.3)
    pg.route(
        "**/api/settings", lambda r: r.abort() if r.request.method == "POST" else r.continue_()
    )
    pg.fill("#setSysPrompt", "Answer in Dutch.")
    pg.keyboard.press("Escape")
    # The dialog is closed by the time it fails, so the page says it.
    pg.wait_for_selector("#appToast.show:has-text('not saved')", timeout=5000)
    pg.unroute("**/api/settings")
    pg.evaluate("openSettings('personalization')")
    assert pg.input_value("#setSysPrompt") == "Answer in Dutch."
    pg.keyboard.press("Escape")
    until(lambda: gw.get_settings()["system_prompt"] == "Answer in Dutch.")


def test_instructions_that_are_too_long_say_they_were_cut(pg):
    pg.evaluate("openSettings('personalization')")
    pg.focus("#setSysPrompt")
    pg.evaluate("document.execCommand('insertText',false,'word '.repeat(2000))")
    assert len(pg.input_value("#setSysPrompt")) == 8000
    assert "cut off" in pg.inner_text("#sysPromptCount")


def test_a_tab_from_before_a_restart_says_to_reload(gw, pg):
    pg.evaluate("openSettings('personalization')")
    pg.wait_for_selector('[data-setting="response_style"] [data-value="concise"]')
    # What a restart of the app does to a tab that stays open: a new key.
    gw.token = "a-new-key"
    pg.click('[data-setting="response_style"] [data-value="concise"]')
    until(lambda: "Reload the page" in pg.inner_text("#settingsStatus"))
    pg.reload()
    until(lambda: pg.evaluate("state.bootReady"))
    pg.evaluate("openSettings('personalization')")
    pg.click('[data-setting="response_style"] [data-value="concise"]')
    until(lambda: gw.get_settings()["response_style"] == "concise")


def test_a_page_that_can_not_open_says_why_and_how_to_go_on(gw, pg, monkeypatch):
    # "Could not open the workspace. Check that the local gateway is running" was all of it, and
    # after a restart of the app "Try again" went on failing for as long as it was pressed.
    def full():
        raise gateway_module._Refused(500, "Your disk is full.")

    with monkeypatch.context() as patch:
        patch.setattr(gw, "bootstrap", full)
        pg.evaluate("boot()")
        pg.wait_for_selector(".boot-state.error:has-text('Your disk is full.')", timeout=5000)
    pg.click(".boot-retry:has-text('Try again')")
    until(lambda: pg.evaluate("state.bootReady"))

    gw.token = "a-new-key"  # what a restart does to a tab that stays open
    pg.evaluate("boot()")
    pg.click(".boot-retry:has-text('Reload')")
    until(lambda: pg.evaluate("typeof state==='object'&&state.bootReady"))
    assert pg.query_selector(".boot-state") is None


def test_after_erasing_everything_settings_lists_nothing(gw, pg):
    memory.remember("Sam has a cat named Miso")
    send(pg, "hi there")
    pg.wait_for_selector(".msg-body:has-text('Hello from the fake model.')", timeout=15000)
    pg.evaluate("openSettings('personalization')")
    pg.wait_for_selector("#stMemList:has-text('Miso')", timeout=5000)
    pg.click("#stTab-data")
    pg.click("#stEraseAll")
    pg.click("#confirmOk")
    pg.wait_for_selector("#settingsStatus:has-text('All data erased')", timeout=5000)
    pg.click("#stTab-personalization")
    pg.wait_for_selector("#stMemList:has-text('Nothing yet')", timeout=5000)
    assert "Miso" not in pg.inner_text("#stMemList")


def test_a_refused_memory_edit_keeps_what_was_typed(gw, pg):
    memory.remember("Sam has a dog named Rex")
    pg.evaluate("openSettings('personalization')")
    pg.click("#stMemList [data-act='edit']")
    typed = "Sam's key is sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
    pg.fill("#stMemList input", typed)
    pg.press("#stMemList input", "Enter")
    pg.wait_for_selector("#appToast.show:has-text('Secrets are never saved')", timeout=5000)
    assert pg.input_value("#stMemList input") == typed
    pg.press("#stMemList input", "Escape")
    pg.wait_for_selector("#stMemList:has-text('named Rex')", timeout=5000)
    assert pg.is_visible("#settingsModal")


def test_what_a_switch_says_is_what_happens(gw, pg):
    # "Watch my schedule" says nothing about tools that would put something in it and are off.
    gw.update_settings({"tool_groups": {"reminders": False}})
    pg.evaluate("openSettings('notifications')")
    until(lambda: "turn on “Reminders” under Tools" in pg.inner_text("#stReminders"))
    gw.update_settings({"tool_groups": {"reminders": True}})
    pg.evaluate("openSettings('notifications')")
    until(lambda: "Ask for one in a chat" in pg.inner_text("#stReminders"))
    # Nothing looks at the schedule, so there is nothing to notify about.
    pg.eval_on_selector("#setProactive", "e=>e.click()")
    until(lambda: pg.is_disabled("#setDesktopNotifications"))
    # No voices on the device: the sample said nothing and gave no reason.
    pg.click("#stTab-voice")
    pg.evaluate("voices=[]; loadVoices=()=>{}")
    pg.click("#stVoiceTest")
    pg.wait_for_selector("#settingsStatus.error:has-text('no voices')", timeout=5000)
    # Every voice can be picked, not only the English ones.
    pg.evaluate(
        "voices=[{name:'Xander',lang:'nl-NL'},{name:'David',lang:'en-US'}]; populateVoiceSelect()"
    )
    assert pg.locator("#setVoice option").all_inner_texts() == [
        "Auto",
        "David \u2014 en-US",
        "Xander \u2014 nl-NL",
    ]
    # Without suggestions the empty chat no longer points at a "start with one of these".
    pg.click("#closeSettings")
    assert "start with one of these" in pg.inner_text(".j-empty")
    pg.evaluate("setPref('starters',false)")
    assert "start with one of these" not in pg.inner_text(".j-empty")


def test_the_memory_list_talks_to_the_person_it_is_about(gw, pg):
    memory.remember("Sam drinks tea")
    pg.evaluate("openSettings('personalization')")
    pg.wait_for_selector("#stMemList:has-text('About you')", timeout=5000)
    # Finding is for a long list. The box was marked hidden and drawn anyway.
    assert not pg.is_visible("#stMemFilter")
    for n in range(7):
        memory.remember(f"Sam knows someone called {'ABCDEFG'[n] * 4}", "people")
    pg.evaluate("stLoadMemory()")
    pg.wait_for_selector("#stMemFilter", state="visible", timeout=5000)


def test_what_was_noticed_while_nobody_was_there_is_said_once(gw, pg):
    until(lambda: pg.evaluate("localStorage.getItem(NOTICED_KEY)"))
    memory.remember("Sam studies physics", source="noticed")
    back = "_noticedAsked=0; tellNoticed()"  # what coming back to the window does
    pg.evaluate(back)
    pg.wait_for_selector("#appToast.show:has-text('Sam studies physics')", timeout=5000)
    pg.click("#appToast .toast-act")
    pg.wait_for_selector("#stMemList:has-text('Noticed in a chat')", timeout=5000)
    pg.reload()
    until(lambda: pg.evaluate("state.bootReady"))
    pg.evaluate(back)
    assert pg.query_selector("#appToast.show") is None


def test_a_removed_skill_comes_back_with_undo(gw, pg):
    steps = "1. List the folder.\n2. Make a folder per type.\n3. Move each file into its folder."
    skills.save_skill("tidy-downloads", "Sort the Downloads folder by file type", steps)
    pg.evaluate("openSettings('personalization')")
    pg.click("#stSkillList [data-act='remove']")
    pg.click("#confirmOk")
    pg.wait_for_selector("#appToast.show:has-text('Skill removed')", timeout=5000)
    assert skills.learned_skills() == []
    pg.click("#appToast .toast-act")
    pg.wait_for_selector("#stSkillList:has-text('tidy-downloads')", timeout=5000)
    assert len(skills.learned_skills()) == 1


def test_a_question_hands_the_keyboard_back_to_settings(gw, pg):
    from cagentic import paired_devices

    paired_devices.pair("Phone")
    paired_devices.pair("Tablet")
    pg.evaluate("openSettings('devices')")
    pg.wait_for_selector("#stDevices button")
    inside = "$('#settingsModal').contains(document.activeElement)"
    pg.click("#stDevices button >> nth=0")
    pg.click("#confirmCancel")
    until(lambda: pg.evaluate("document.activeElement.dataset.act") == "remove")
    for left in (1, 0):
        pg.click("#stDevices button >> nth=0")
        pg.click("#confirmOk")
        until(lambda n=left: pg.locator("#stDevices button").count() == n)
        until(lambda: pg.evaluate(inside))


def test_the_look_stays_when_the_app_comes_up_on_another_port(gw, pg):
    # A browser keeps localStorage per port: after "Port" was changed, or when another program had
    # it, theme, text size and voice were back to how they came.
    pg.evaluate("openSettings('appearance')")
    pg.click('.theme-tiles [data-value="light"]')
    pg.click('[data-pref="textSize"] [data-value="large"]')
    look = "[document.documentElement.dataset.theme, document.documentElement.dataset.text]"
    assert pg.evaluate(look) == ["light", "large"]

    def come_up_on(port):
        gw.stop()
        gw.requested_port = port
        assert gw.start() and gw.port == port
        pg.goto(f"http://127.0.0.1:{port}/")
        until(lambda: pg.evaluate("state.bootReady"))

    come_up_on(PORT + 1)
    assert pg.evaluate(look) == ["light", "large"]
    # What was chosen last counts, not what the first port still remembers.
    pg.evaluate("setPref('textSize','small')")
    come_up_on(PORT)
    assert pg.evaluate(look) == ["light", "small"]


def test_the_browser_switch_shows_how_to_connect_chrome(gw, pg):
    """The switch gave the model tools that could do nothing, and no word about the extension."""
    pg.evaluate("openSettings('tools')")
    pg.click("label.toggle:has(#tg-browser)")
    box = pg.locator("#stBrowser")
    sync_api.expect(box).to_contain_text("Not connected")
    folder = pg.inner_text("#stBrowserFolder")
    assert (Path(folder) / "connection.json").is_file(), "there is something to load"
    bridge = gw.agent.state.browser
    try:
        bridge._polls["chrome"], bridge._seen["chrome"] = 1, time.monotonic()
        sync_api.expect(box.locator(".st-provider-state")).to_have_text("Connected")
        assert not pg.locator("#stBrowserSteps").is_visible()
        pg.click("label.toggle:has(#tg-browser)")
        sync_api.expect(box).to_be_hidden()
    finally:
        bridge.stop()
